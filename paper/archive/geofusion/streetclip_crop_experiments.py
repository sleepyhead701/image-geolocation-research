"""Independent CLAHE, crop-gate and candidate-gate trials against Release v1."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from .cache import canonical_hash
from .foundation_train import CountryHead
from .residual_cache import atomic_json
from .streetclip_crop_fusion import CropFusion, FUSION, fit_fusion, score_features
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_linear_la_rerank import FIELDS, emit_test, saved_reference, separate_output
from .streetclip_lora_rerank import CONFIG, fit_reranker, paired_changes
from .streetclip_rerank import local_scores, rerank


MANIFEST = 'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
COUNTS = {'train': 34997, 'val': 7495, 'test': 7504}
RELEASE_HASHES = {
    406: '13694ca225159de8a173ef30f0d80a2d77a091109ae82ed1921bbcb0b3db6700',
    407: 'ec7ea65a00cec7528db1d2df9236a493f52ab109fd1ca7f1be788987cd804e15',
    408: 'c519a711aee85a776a0da0dfdeb16ced8c6eedbc0e9b779bdf43d9367ed96487',
}
VARIANTS = {'clahe': ('original_crops_retrained', 'clahe_crops'),
            'fusion': ('crop_gate_mlp_control', 'crop_gate'),
            'candidate': ('candidate_gate_mlp_control', 'candidate_gate')}
BASELINE = 'baseline_release_6433'


def tensors_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


def verify_sources(baseline, labels, rows, dataset):
    if dataset['manifest_sha256'] != MANIFEST:
        raise ValueError('Wrong GeoGuessr manifest')
    proof = {}
    for seed in SEEDS:
        folder = baseline/f'seed_{seed}'
        complete = load_json(folder/'complete.json')
        bundle_path = folder/'inference.pt'
        bundle_sha = file_sha256(bundle_path)
        if bundle_sha != RELEASE_HASHES[seed] or complete['inference_sha256'] != bundle_sha:
            raise ValueError('Baseline is not the published three-seed Release')
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=True)
        if (bundle['labels'] != labels or bundle['manifest_sha256'] != MANIFEST
                or bundle['seed'] != seed or bundle['size'] != [672,294] or bundle['crop_size'] != 336):
            raise ValueError('Released bundle metadata differs')
        global_path, local_path = folder/'global/best.pt', folder/'local/best.pt'
        global_sha, local_sha = file_sha256(global_path), file_sha256(local_path)
        local_meta = load_json(folder/'local/training_complete.json')
        if (global_sha != complete['selection']['global']['checkpoint_sha256']
                or local_sha != local_meta['checkpoint_sha256']
                or local_meta != complete['selection']['local']
                or local_meta['spec']['config'] != CONFIG or local_meta['spec']['seed'] != seed
                or local_meta['weight'] != bundle['lambda']):
            raise ValueError('Baseline global/local checkpoint provenance differs')
        global_state = torch.load(global_path, map_location='cpu', weights_only=True)
        local_state = torch.load(local_path, map_location='cpu', weights_only=True)
        if (not tensors_equal(global_state['head'], bundle['head'])
                or not tensors_equal(global_state['adapters'], bundle['adapters'])
                or not tensors_equal(local_state['model'], bundle['local_head'])):
            raise ValueError('Bundle tensors differ from training checkpoints')
        cache = folder/'features'
        meta = load_json(cache/'complete.json')
        spec = meta['spec']
        if (spec['manifest_sha256'] != MANIFEST or spec['seed'] != seed
                or spec['checkpoint_sha256'] != global_sha or spec['global_width_height'] != [672,294]
                or meta['fingerprint'] != canonical_hash(spec) or meta['images'] != len(rows)
                or meta['dimension'] != 768 or spec['pretrained_weights'] != bundle['native_weights']
                or local_meta['spec']['provenance']['cache'] != meta['fingerprint']
                or load_json(cache/'paths.json') != [r['relative_path'] for r in rows]):
            raise ValueError('Released features differ from the original LoRA/split')
        for name, expected in meta['sha256'].items():
            if file_sha256(cache/name) != expected:
                raise ValueError('Baseline feature bytes changed: '+name)
        for name, shape in [('global.npy', (len(rows),768)), ('crops.npy', (len(rows),4,768))]:
            array = np.load(cache/name, mmap_mode='r')
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError('Invalid baseline feature array')
        metric = load_json(folder/'test/metrics.json')
        if metric['manifest_sha256'] != MANIFEST or metric['samples'] != COUNTS['test'] or metric['seed'] != seed:
            raise ValueError('Baseline test metrics cover another split')
        proof[str(seed)] = {'bundle_sha256': bundle_sha, 'global_sha256': global_sha,
            'local_sha256': local_sha, 'cache_fingerprint': meta['fingerprint'],
            'features_sha256': meta['sha256'], 'native_weights': bundle['native_weights'],
            'reference_sha256': {name: file_sha256(folder/'test'/name)
                                 for name in ('metrics.json','predictions.csv')}}
    return proof


def load_heads(baseline, seed, labels, device):
    bundle = torch.load(baseline/f'seed_{seed}/inference.pt', map_location='cpu', weights_only=True)
    dimension = bundle['head']['linear.weight'].shape[1]
    global_head = CountryHead(dimension, len(labels)).to(device).eval().requires_grad_(False)
    local = CountryHead(dimension, len(labels)).to(device).eval().requires_grad_(False)
    global_head.load_state_dict(bundle['head'])
    local.load_state_dict(bundle['local_head'])
    return global_head, local, bundle


def split_inputs(baseline, seed, rows, split, device, crop_override=None):
    cache = baseline/f'seed_{seed}/features'
    ids = [i for i, row in enumerate(rows) if row['split'] == split]
    records = [rows[i] for i in ids]
    gx = torch.from_numpy(np.load(cache/'global.npy', mmap_mode='r')[ids].copy()).to(device)
    path = cache/'crops.npy' if crop_override is None else crop_override
    crops = torch.from_numpy(np.load(path, mmap_mode='r')[ids].copy()).to(device)
    targets = torch.tensor([int(row['label_id']) for row in records], device=device)
    return gx, crops, targets, records


def prepare_clahe(args, seed, rows, proof, device):
    reuse_root = getattr(args, 'reuse_clahe_root', None)
    if reuse_root is not None and (reuse_root/f'seed_{seed}').exists():
        from .streetclip_clahe_recovery import reuse_clahe_cache
        reused = reuse_clahe_cache(reuse_root/f'seed_{seed}', rows,
            {'seed': seed, 'manifest_sha256': MANIFEST, **proof[str(seed)]})
        atomic_json(args.output/f'reused_clahe_seed_{seed}.json', reused)
        print({'stage': 'clahe_cache_reused', **reused}, flush=True)
        return Path(reused['path'])
    from .foundation_backbones import download_model, load_encoder
    from .foundation_cache import RawImages
    from .streetclip_adapt import attach_lora, encode_train, restore_adapters
    from .streetclip_clahe import build_clahe_cache
    from .streetclip_views import encode_e2_tiles
    bundle = torch.load(args.baseline/f'seed_{seed}/inference.pt', map_location='cpu', weights_only=True)
    native = download_model('streetclip', args.models_root)
    if load_json(native/'verified_weights.json') != bundle['native_weights']:
        raise ValueError('CLAHE encoder uses different upstream weights')
    model, processor = load_encoder('streetclip', native, device)
    attach_lora(model, bundle['lora'])
    restore_adapters(model, bundle['adapters'])
    model.eval().requires_grad_(False)
    indices = [i for i, row in enumerate(rows) if row['split'] == 'val'][:8]
    data = RawImages(args.data_root, [rows[i] for i in indices])
    images = [data[i][0] for i in range(len(data))]
    with torch.inference_mode():
        original = encode_e2_tiles(images, model, processor, device)
        global_features = encode_train(images, model, processor, device, (672,294))
    cache = args.baseline/f'seed_{seed}/features'
    expected_crops = torch.from_numpy(np.load(cache/'crops.npy', mmap_mode='r')[indices].copy()).to(device)
    expected_global = torch.from_numpy(np.load(cache/'global.npy', mmap_mode='r')[indices].copy()).to(device)
    if (float((original*expected_crops).sum(-1).min()) < .999
            or float((global_features*expected_global).sum(-1).min()) < .999):
        raise ValueError('Real GPU original-view replay failed before CLAHE extraction')
    atomic_json(args.output/f'gpu_preflight_seed_{seed}.json',
        {'gpu': torch.cuda.get_device_name(device), 'original_crops_match': True,
         'original_global_match': True, 'validation_images': len(indices)})
    directory = args.output/f'clahe_features/seed_{seed}'
    build_clahe_cache(directory, rows, args.data_root, model, processor, device,
        {'seed': seed, 'manifest_sha256': MANIFEST, **proof[str(seed)]})
    del model, processor, original, global_features, expected_crops, expected_global
    torch.cuda.empty_cache()
    return directory/'crops.npy'


def local_predictions(directory, variant, gx, crops, embeddings, labels, device):
    meta = load_json(directory/'training_complete.json')
    chosen = torch.load(directory/'best.pt', map_location=device, weights_only=True)
    if chosen['spec'] != meta['spec'] or file_sha256(directory/'best.pt') != meta['checkpoint_sha256']:
        raise ValueError('Selected crop head changed')
    if variant in ('original_crops_retrained', 'clahe_crops'):
        head = CountryHead(crops.shape[-1], len(labels)).to(device)
        head.load_state_dict(chosen['model'])
        head.eval().requires_grad_(False)
        with torch.no_grad():
            scores = local_scores(head, crops, 'classwise')
    else:
        head = CropFusion(crops.shape[-1], len(labels), embeddings, variant, FUSION['hidden']).to(device)
        head.load_state_dict(chosen['model'])
        head.eval().requires_grad_(False)
        scores = score_features(head, gx, crops)
    return scores, meta


def run_experiment(args, labels, rows, support, dataset, device):
    proof = verify_sources(args.baseline, labels, rows, dataset)
    from . import streetclip_clahe, streetclip_crop_fusion, streetclip_lora_rerank, streetclip_rerank
    sources = [Path(__file__), *(Path(m.__file__) for m in (
        streetclip_clahe, streetclip_crop_fusion, streetclip_lora_rerank, streetclip_rerank))]
    reuse_root = getattr(args, 'reuse_clahe_root', None)
    if reuse_root is not None:
        from . import streetclip_clahe_recovery
        sources.append(Path(streetclip_clahe_recovery.__file__))
    plan = {'method': args.method, 'baseline': str(args.baseline), 'baseline_release': 'streetclip-lora672-rerank-v1',
        'manifest_sha256': dataset['manifest_sha256'], 'split_counts': dataset['split_counts'],
        'seeds': list(SEEDS), 'variants': list(VARIANTS[args.method]), 'inputs': proof,
        'training': CONFIG, 'fusion': FUSION, 'clahe': streetclip_clahe.CLAHE,
        'source_sha256': {p.name: file_sha256(p) for p in sources},
        'selection': 'Train only; per-seed epoch/lambda on validation; seal every variant/seed before test',
        'candidate_policy': 'Fixed original raw-image global Top-5; all 124 labels used in training loss',
        'candidate_information': 'Frozen country classifier weights trained on train; never the true label',
        'scope': 'One independent method per job; CLAHE is never combined with either learned gate'}
    if reuse_root is not None:
        plan['reuse_clahe_root'] = str(reuse_root.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json') != plan:
        raise ValueError('Experiment changed; use another output')
    atomic_json(args.output/'experiment.json', plan)
    if (args.output/'complete.json').exists():
        return load_json(args.output/'complete.json')
    selections, clahe_paths = [], {}
    for seed in SEEDS:
        if args.method == 'clahe':
            clahe_paths[seed] = prepare_clahe(args, seed, rows, proof, device)
        global_head, baseline_local, bundle = load_heads(args.baseline, seed, labels, device)
        embeddings = global_head.linear.weight.detach()
        for variant in VARIANTS[args.method]:
            override = clahe_paths[seed] if variant == 'clahe_crops' else None
            gx, crops, targets, _ = split_inputs(args.baseline, seed, rows, 'train', device, override)
            vx, vcrops, vy, _ = split_inputs(args.baseline, seed, rows, 'val', device, override)
            with torch.no_grad():
                base, vbase = global_head(gx), global_head(vx)
            directory = args.output/f'train/{variant}/seed_{seed}'
            provenance = {'baseline': proof[str(seed)], 'source_sha256': plan['source_sha256'],
                          'variant': variant}
            if override is not None:
                provenance['clahe_cache'] = load_json(override.parent/'complete.json')
            if args.method == 'clahe':
                selected = fit_reranker(directory, seed, (crops, targets, base), (vcrops, vy, vbase),
                    labels, support, device, provenance, config=CONFIG)
            else:
                selected = fit_fusion(directory, seed, variant, (gx, crops, targets, base),
                    (vx, vcrops, vy, vbase), embeddings, labels, support, device, provenance, config=FUSION)
            selections.append({'seed': seed, 'variant': variant, **{key: selected[key]
                for key in ('epoch','weight','val_macro_f1','val_top1')},
                'trainable_parameters': selected.get('trainable_parameters', 768*len(labels))})
            del gx, crops, targets, vx, vcrops, vy, base, vbase
        if args.method != 'clahe':
            counts = [row['trainable_parameters'] for row in selections if row['seed'] == seed]
            if len(set(counts)) != 1:
                raise ValueError('Gate and MLP control have unequal trainable parameter counts')
        del global_head, baseline_local, bundle, embeddings
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    # Seal every method/seed choice before the first new test evaluation.
    validation_winner = max(VARIANTS[args.method], key=lambda variant: (
        np.mean([s['val_macro_f1'] for s in selections if s['variant'] == variant]),
        np.mean([s['val_top1'] for s in selections if s['variant'] == variant])))
    selection = {'test_used_for_selection': False, 'per_seed': selections, 'method': args.method,
                 'variant_chosen_by_validation': validation_winner}
    path = args.output/'selected_by_validation.json'
    if path.exists() and load_json(path) != selection:
        raise ValueError('Sealed validation selection changed')
    atomic_json(path, selection)
    selection_sha = file_sha256(path)
    save_csv(args.output/'selected_by_validation.csv', selections, list(selections[0]))
    print({'stage': 'validation_sealed', **selection}, flush=True)
    results = {variant: [] for variant in (BASELINE, *VARIANTS[args.method])}
    changes, diagnostics = [], []
    for seed in SEEDS:
        gx, original_crops, targets, records = split_inputs(args.baseline, seed, rows, 'test', device)
        global_head, baseline_local, bundle = load_heads(args.baseline, seed, labels, device)
        with torch.no_grad():
            base = global_head(gx)
            baseline_ids, baseline_scores = rerank(base, local_scores(baseline_local, original_crops, 'classwise'), bundle['lambda'])
        saved_ids, _ = saved_reference(args.baseline/f'seed_{seed}/test', records, labels, support, device)
        if not torch.equal(baseline_ids, saved_ids):
            raise ValueError('Published baseline ranking replay differs')
        predictions, score_map = {BASELINE: baseline_ids}, {BASELINE: baseline_scores}
        for variant in VARIANTS[args.method]:
            crops = original_crops
            if variant == 'clahe_crops':
                _, crops, _, _ = split_inputs(args.baseline, seed, rows, 'test', device, clahe_paths[seed])
            scores, meta = local_predictions(args.output/f'train/{variant}/seed_{seed}', variant,
                gx, crops, global_head.linear.weight.detach(), labels, device)
            predictions[variant], score_map[variant] = rerank(base, scores, meta['weight'])
            if not torch.equal(predictions[variant].sort(1).values, base.topk(5,1).indices.sort(1).values):
                raise ValueError('New method changed raw global Top-5')
        for variant in results:
            metric, diag = emit_test(args.output/f'seed_{seed}/{variant}/test', predictions[variant],
                score_map[variant], targets, records, labels, support, dataset['manifest_sha256'], seed,
                {'variant': variant, 'selection_sha256': selection_sha, 'baseline_bundle_sha256': proof[str(seed)]['bundle_sha256']})
            results[variant].append(metric)
            diagnostics.extend({'variant': variant, 'seed': seed, 'cohort': group, **values} for group, values in diag.items())
            if metric['top5_accuracy'] != results[BASELINE][-1]['top5_accuracy']:
                raise ValueError('Top-5 accuracy changed')
        control = VARIANTS[args.method][0]
        for reference in (BASELINE, control):
            for variant in VARIANTS[args.method]:
                if variant == reference:
                    continue
                changes.extend({'reference': reference, 'variant': variant, **row} for row in
                    paired_changes(predictions[reference], predictions[variant], targets, support, seed))
        del gx, original_crops, crops, targets, global_head, baseline_local, bundle, predictions, score_map, scores
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summary = [summarize_results(name, metrics) for name, metrics in results.items()]
    by_name = {row['variant']: row for row in summary}
    comparisons = [{'reference': reference, 'variant': variant, 'metric': field,
        'reference_mean': by_name[reference][field+'_mean'], 'candidate_mean': by_name[variant][field+'_mean'],
        'change_percentage_points': 100*(by_name[variant][field+'_mean']-by_name[reference][field+'_mean'])}
        for reference in (BASELINE, VARIANTS[args.method][0]) for variant in VARIANTS[args.method]
        if reference != variant for field in FIELDS]
    save_csv(args.output/'test_mean_std.csv', summary, list(summary[0]))
    save_csv(args.output/'comparison_five_metrics.csv', comparisons, list(comparisons[0]))
    save_csv(args.output/'paired_changes.csv', changes, list(changes[0]))
    save_csv(args.output/'tail_precision_recall.csv', diagnostics, list(diagnostics[0]))
    if verify_sources(args.baseline, labels, rows, dataset) != proof:
        raise ValueError('An original baseline input changed')
    complete = {'plan': plan, 'results': summary, 'selection': selection,
        'variant_chosen_by_validation': validation_winner, 'original_inputs_unchanged': True,
        'baseline_replay_passed': True, 'top5_preserved': True, 'training_runs': len(selections)}
    atomic_json(args.output/'complete.json', complete)
    print({'stage': 'complete', 'method': args.method, 'results': summary}, flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=tuple(VARIANTS), required=True)
    for name in ('root','baseline','prepared','data-root','models-root','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--reuse-clahe-root', type=Path,
                        help='Read completed, provenance-checked caches from a previous CLAHE run')
    args = parser.parse_args()
    for name in ('baseline','prepared','data_root','models_root','output'):
        if not getattr(args, name).resolve().is_relative_to(args.root.resolve()):
            raise ValueError('Path leaves the authorized project root')
    separate_output(args.output, [args.baseline, args.prepared, args.data_root, args.models_root, Path(__file__).parent])
    if args.reuse_clahe_root is not None:
        if args.method != 'clahe' or not args.reuse_clahe_root.resolve().is_relative_to(args.root.resolve()):
            raise ValueError('CLAHE reuse must stay inside the authorized root')
        separate_output(args.output, [args.reuse_clahe_root])
    if not torch.cuda.is_available():
        raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2)
    labels, rows, support, dataset = load_prepared(args.prepared)
    if len(labels) != 124 or len(rows) != 49996 or dataset['split_counts'] != COUNTS:
        raise ValueError('Use the full locked visual-grouped split')
    run_experiment(args, labels, rows, support, dataset, torch.device('cuda'))


if __name__ == '__main__':
    main()
