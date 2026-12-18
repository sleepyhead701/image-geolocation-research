"""Controlled XAI-guided region/feature residuals on the exact 64.32% system."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import ImageDraw
import torch
from torch.nn import functional as F

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from geobaseline.preprocessing import mask_interface, FILL
from .cache import canonical_hash
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, restore_adapters, encode_train
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_linear_la import validate_adapted_source, tail_diagnostics
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_rerank import CONFIG, fit_reranker, split_cache, verify_replay, paired_changes, five_deltas
from .streetclip_lora_xai import relocate, stratified_cases
from .streetclip_rerank import local_scores, rank_report, rerank, evaluate, WEIGHTS
from .streetclip_xai_regions import SIZE, FEATURE_KEYS, build_cache


BRANCHES = ('extra_e2', 'random4', 'gradcam4', 'finer4', 'uniform_dense', 'xai_dense',
            'random_uniform_fusion', 'finer_xai_fusion')
FIELDS = ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported', 'macro_f1_1-19', 'macro_f1_20-99')


def lock_candidates(full_scores, global_logits):
    """Preserve the original GLOBAL candidate pool, even after the old reranker."""
    candidates = global_logits.topk(5, dim=1).indices
    floor = full_scores.amin(1, keepdim=True)-10000.
    locked = floor.expand_as(full_scores).clone()
    return locked.scatter(1, candidates, full_scores.gather(1, candidates))


def verify_sources(adapted, suite, labels, rows, dataset):
    proof = {}
    from . import streetclip_adapt
    for seed in SEEDS:
        path = suite/f'lora/seed_{seed}/best.pt'
        sha = file_sha256(path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        spec = state['spec']
        if (sha != load_json(path.parent/'complete.json')['checkpoint_sha256']
                or spec['source_sha256'] != file_sha256(Path(streetclip_adapt.__file__))
                or spec['seed'] != seed or spec['method'] != 'lora' or spec['size'] != list(SIZE)
                or spec['manifest_sha256'] != dataset['manifest_sha256'] or spec['initial_head']['labels'] != labels):
            raise ValueError('Original LoRA checkpoint provenance changed')
        cache = adapted/f'features/seed_{seed}'
        meta = validate_adapted_source(cache, rows, dataset['manifest_sha256'], seed, sha)
        if (file_sha256(cache/'crops.npy') != meta['sha256']['crops.npy']
                or np.load(cache/'crops.npy', mmap_mode='r').shape != (len(rows), 4, meta['dimension'])):
            raise ValueError('Old E2 crop cache changed')
        directory = adapted/f'seed_{seed}/classwise'
        chosen = load_json(directory/'training_complete.json')
        local_sha = file_sha256(directory/'best.pt')
        if local_sha != chosen['checkpoint_sha256']:
            raise ValueError('Old local reranker checkpoint changed')
        local = torch.load(directory/'best.pt', map_location='cpu', weights_only=True)
        if (local['spec'] != chosen['spec'] or chosen['spec']['config'] != CONFIG
                or chosen['spec']['seed'] != seed
                or chosen['spec']['provenance']['checkpoint_sha256'] != sha
                or chosen['spec']['provenance']['cache_fingerprint'] != meta['fingerprint']):
            raise ValueError('Old reranker no longer matches its LoRA encoder/crops')
        reference = adapted/f'seed_{seed}/lora_classwise_rerank/test'
        metric = load_json(reference/'metrics.json')
        if metric['manifest_sha256'] != dataset['manifest_sha256'] or metric['samples'] != dataset['split_counts']['test']:
            raise ValueError('Old 64.32% reference has another split')
        proof[str(seed)] = {'adapter_sha256': sha, 'local_sha256': local_sha, 'old_lambda': chosen['weight'],
            'cache_fingerprint': meta['fingerprint'], 'feature_sha256': meta['sha256'],
            'reference_metrics_sha256': file_sha256(reference/'metrics.json'),
            'reference_predictions_sha256': file_sha256(reference/'predictions.csv')}
    reference_mean = mean(load_json(adapted/f'seed_{seed}/lora_classwise_rerank/test/metrics.json')['macro_f1_supported']
                          for seed in SEEDS)
    if abs(reference_mean-.6431823491865656) > 1e-12:
        raise ValueError('The chosen original reference is not the verified 64.32% system')
    return proof


def load_heads(suite, adapted, seed, labels, device):
    state = torch.load(suite/f'lora/seed_{seed}/best.pt', map_location='cpu', weights_only=True)
    original = state['spec']['initial_head']
    head = CountryHead(state['head']['linear.weight'].shape[1], len(labels),
                       original['head']['kind'], original['config']['cosine_scale']).to(device)
    head.load_state_dict(state['head'])
    local_state = torch.load(adapted/f'seed_{seed}/classwise/best.pt', map_location='cpu', weights_only=True)
    meta = load_json(adapted/f'seed_{seed}/classwise/training_complete.json')
    local = CountryHead(state['head']['linear.weight'].shape[1], len(labels)).to(device)
    local.load_state_dict(local_state['model'])
    return head.eval().requires_grad_(False), local.eval().requires_grad_(False), state, meta


def branch_features(cache, key, rows, device, split, old_crops):
    ids = [i for i, r in enumerate(rows) if r['split'] == split]

    def get(name):
        return torch.from_numpy(np.load(cache/(name+'.npy'), mmap_mode='r')[ids].copy()).to(device)

    if key == 'extra_e2':
        return old_crops
    if key in ('random4', 'gradcam4', 'finer4'):
        return get(key[:-1])
    if key in ('uniform_dense', 'xai_dense'):
        return get(key)
    if key in ('random_uniform_fusion', 'finer_xai_fusion'):
        crops, dense = (get('random'), get('uniform_dense')) if key.startswith('random') else (get('finer'), get('xai_dense'))
        return F.normalize(torch.cat((crops, dense.expand(-1, 4, -1)), dim=-1), dim=-1)
    raise ValueError('Unknown branch')


def select_branch(validation):
    candidates = []
    for name in ('reference_6432', *BRANCHES):
        group = [r for r in validation if r['variant'] == name]
        if len(group) != len(SEEDS) or {r['seed'] for r in group} != set(SEEDS):
            raise ValueError('Need all three validation seeds for every branch')
        candidates.append({'variant': name, 'val_macro_f1_mean': mean(r['val_macro_f1'] for r in group),
                           'val_macro_f1_std': stdev(r['val_macro_f1'] for r in group),
                           'val_top1_mean': mean(r['val_top1'] for r in group)})
    order = ('reference_6432', *BRANCHES)
    return max(candidates, key=lambda r: (r['val_macro_f1_mean'], r['val_top1_mean'], -order.index(r['variant']))), candidates


def export_examples(cache, rows, support, root, output, seed, model, processor, head, device):
    """Stratified VALIDATION cases selected before consulting predictions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cases = stratified_cases([r for r in rows if r['split'] == 'val'], support, seed)
    mapping = {r['relative_path']: i for i, r in enumerate(rows)}
    boxes = np.load(cache/'boxes.npy', mmap_mode='r')
    maps = np.load(cache/'maps.npy', mmap_mode='r')
    diagnostics = []
    output.mkdir(parents=True, exist_ok=True)
    for case in cases:
        row = case['row']
        idx = mapping[row['relative_path']]
        raw = RawImages(root, [row])[0][0]
        image = mask_interface(raw)
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.5), layout='constrained')
        axes[0].imshow(image)
        axes[0].set_title(f"True: {row['label']} | {case['group']}")
        for ax, family, title in zip(axes[1:], range(3), ['Random control', 'Grad-CAM crops', 'Finer-CAM crops']):
            ax.imshow(image)
            for number, box in enumerate(boxes[idx, family]):
                x0, y0, x1, y1 = box
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, linewidth=2,
                                       edgecolor=['#E5A000', '#118AB2', '#EF476F', '#06A77D'][number]))
            ax.set_title(title)
        for ax in axes:
            ax.axis('off')
        fig.savefig(output/(hashlib_name(row['relative_path'])+'.png'), dpi=125)
        plt.close(fig)
        # Fixed target/rival margin, equal-size SINGLE-box deletion vs random.
        # This small diagnostic does not select models or claim causal faithfulness.
        images = [image]
        for family in range(3):
            covered = image.copy()
            ImageDraw.Draw(covered).rectangle(tuple(int(x) for x in boxes[idx, family, 0]), fill=FILL)
            images.append(covered)
        with torch.inference_mode():
            logits = head(encode_train(images, model, processor, device, SIZE))
        target, runner = logits[0].topk(2).indices.tolist()
        margins = logits[:, target]-logits[:, runner]
        diagnostics.append({'relative_path': row['relative_path'], 'seed': seed, 'cohort': case['group'],
            'selection': 'stratified_validation_before_predictions', 'original_margin': float(margins[0]),
            'random_drop': float(margins[0]-margins[1]), 'gradcam_drop': float(margins[0]-margins[2]),
            'finer_drop': float(margins[0]-margins[3]),
            'gradcam_positive_mass': float(maps[idx, 0].sum()), 'finer_positive_mass': float(maps[idx, 1].sum())})
    save_csv(output/'deletion_diagnostic.csv', diagnostics, list(diagnostics[0]))


def hashlib_name(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'suite', 'adapted', 'models-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for name in ('prepared', 'suite', 'adapted', 'models_root', 'output'):
        setattr(args, name, relocate(getattr(args, name), args.root))
    separate_output(args.output, [args.prepared, args.suite, args.adapted, args.models_root, Path(__file__).parent])
    if not torch.cuda.is_available():
        raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2)
    device = torch.device('cuda')
    labels, rows, support, dataset = load_prepared(args.prepared)
    if len(labels) != 124 or len(rows) != 49996 or dataset['split_counts'] != {'train': 34997, 'val': 7495, 'test': 7504}:
        raise ValueError('Expected the full new split')
    proof = verify_sources(args.adapted, args.suite, labels, rows, dataset)
    from . import streetclip_xai_regions, streetclip_lora_rerank, streetclip_views, streetclip_gradcam
    sources = {p.name: file_sha256(p) for p in [Path(__file__), Path(streetclip_xai_regions.__file__),
        Path(streetclip_lora_rerank.__file__), Path(streetclip_views.__file__), Path(streetclip_gradcam.__file__)]}
    plan = {'manifest_sha256': dataset['manifest_sha256'], 'split_counts': dataset['split_counts'],
        'seeds': list(SEEDS), 'branches': list(BRANCHES), 'sources': sources, 'inputs': proof,
        'base': 'Exact frozen LoRA672 + cosine LA0.5 + candidate rerank, job23357',
        'config': CONFIG, 'lambda_grid': list(WEIGHTS), 'subsampled': False,
        'attribution': 'Last pre-attention norm Grad-CAM; Finer-CAM target minus mean other Top5 logits, gamma1',
        'feature_pooling': 'Grad-ECLIP-inspired dense value path, uniform vs Finer-CAM weighting',
        'leakage_policy': 'Only image and predicted global Top5 determine regions/features on EVERY split; no GT targets',
        'selection': 'Epoch/lambda per seed on validation; branch by mean validation Macro-F1 then Top1; reference included',
        'candidate_policy': 'Original global Top5 unchanged across ALL branches; Top5 accuracy therefore fixed',
        'training': 'Only auxiliary heads trained; old encoder, global head and local reranker remain frozen',
        'adaptation_note': 'Not a complete LeGrad or Grad-ECLIP text/region fine-tuning reproduction'}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json') != plan:
        raise ValueError('Experiment changed; use a new output')
    atomic_json(args.output/'experiment.json', plan)
    if (args.output/'complete.json').exists():
        return
    pretrained = download_model('streetclip', args.models_root)
    weights = load_json(pretrained/'verified_weights.json')
    validation = []
    # ALL model selection is finished and sealed before any test evaluation.
    for seed in SEEDS:
        head, local, state, selected = load_heads(args.suite, args.adapted, seed, labels, device)
        old_cache = args.adapted/f'features/seed_{seed}'
        old_meta = load_json(old_cache/'complete.json')
        if weights != old_meta['spec']['pretrained_weights']:
            raise ValueError('Pretrained model differs from the exact LoRA initialization')
        model, processor = load_encoder('streetclip', pretrained, device)
        attach_lora(model, state['spec']['config'])
        restore_adapters(model, state['adapters'])
        model.eval().requires_grad_(False)
        cache = args.output/f'features/seed_{seed}'
        spec = {'seed': seed, 'sources': sources, 'manifest_sha256': dataset['manifest_sha256'],
                'paths_sha256': canonical_hash([r['relative_path'] for r in rows]), 'input': proof[str(seed)],
                'pretrained_weights': weights, 'global_size': list(SIZE), 'crop_canvas': 336,
                'crop_count': 4, 'crop_scales': [.45, .45, .65, .65], 'top5_only_no_ground_truth': True,
                'masking': 'UI masked once BEFORE all region crops; CAM excludes padding/UI patch centres'}
        old_global = np.load(old_cache/'global.npy', mmap_mode='r')
        meta = build_cache(cache, rows, args.root/'data/compressed_dataset', model, processor,
                           head, device, spec, old_global)
        export_examples(cache, rows, support, args.root/'data/compressed_dataset',
                        args.output/f'examples/seed_{seed}', seed, model, processor, head, device)
        del model, processor, old_global, state
        torch.cuda.empty_cache()
        gx, old_crops, y, _ = split_cache(old_cache, rows, device, 'train')
        vx, old_vcrops, vy, val_rows = split_cache(old_cache, rows, device, 'val')
        with torch.no_grad():
            base = head(gx)
            vglobal = head(vx)
            vfull = vglobal+selected['weight']*local_scores(local, old_vcrops, 'classwise')
            train_full = base+selected['weight']*local_scores(local, old_crops, 'classwise')
            vlocked = lock_candidates(vfull, vglobal)
        verify_replay(vglobal, val_rows, args.suite/f'lora/seed_{seed}/validation', labels, support)
        reference = rank_report(vlocked.topk(5, dim=1).indices, vy, labels, support)[0]
        if abs(reference['macro_f1_supported']-selected['val_macro_f1']) > 1e-12 or abs(reference['top1_accuracy']-selected['val_top1']) > 1e-12:
            raise ValueError('Exact old validation reranker replay failed')
        validation.append({'variant': 'reference_6432', 'seed': seed, 'epoch': 0, 'weight': 0.,
            'val_macro_f1': reference['macro_f1_supported'], 'val_top1': reference['top1_accuracy']})
        for variant in BRANCHES:
            x = branch_features(cache, variant, rows, device, 'train', old_crops)
            vx_features = branch_features(cache, variant, rows, device, 'val', old_vcrops)
            provenance = {'manifest_sha256': dataset['manifest_sha256'], 'source': sources,
                          'original': proof[str(seed)], 'cache_fingerprint': meta['fingerprint'], 'variant': variant}
            choice = fit_reranker(args.output/f'heads/{variant}/seed_{seed}', seed, (x, y, train_full),
                (vx_features, vy, vlocked), labels, support, device, provenance)
            validation.append({'variant': variant, 'seed': seed,
                **{k: choice[k] for k in ('epoch', 'weight', 'val_macro_f1', 'val_top1')}})
            del x, vx_features
        del head, local, gx, old_crops, y, vx, old_vcrops, vy, base, vglobal, vfull, train_full, vlocked
        torch.cuda.empty_cache()
    chosen_variant, validation_summary = select_branch(validation)
    selection = {'chosen_variant': chosen_variant, 'test_used_for_selection': False}
    path = args.output/'selected_by_validation.json'
    if path.exists() and load_json(path) != selection:
        raise ValueError('Sealed validation selection changed')
    atomic_json(path, selection)
    save_csv(args.output/'validation_per_seed.csv', validation, list(validation[0]))
    save_csv(args.output/'validation_mean_std.csv', validation_summary, list(validation_summary[0]))
    results = {name: [] for name in ('reference_6432', *BRANCHES)}
    paired, diagnostics = [], []
    for seed in SEEDS:
        head, local, _, selected = load_heads(args.suite, args.adapted, seed, labels, device)
        gx, old_crops, y, records = split_cache(args.adapted/f'features/seed_{seed}', rows, device, 'test')
        with torch.no_grad():
            global_logits = head(gx)
            full = global_logits+selected['weight']*local_scores(local, old_crops, 'classwise')
            locked = lock_candidates(full, global_logits)
            base_ids, base_scores = rerank(locked, None, 0.)
        replay = verify_replay(locked, records, args.adapted/f'seed_{seed}/lora_classwise_rerank/test', labels, support)
        atomic_json(args.output/f'heads/extra_e2/seed_{seed}/old_test_replay.json', replay)
        for variant in results:
            ids, scores = base_ids, base_scores
            if variant != 'reference_6432':
                directory = args.output/f'heads/{variant}/seed_{seed}'
                checkpoint = torch.load(directory/'best.pt', map_location=device, weights_only=True)
                meta = load_json(directory/'training_complete.json')
                if file_sha256(directory/'best.pt') != meta['checkpoint_sha256'] or checkpoint['spec'] != meta['spec']:
                    raise ValueError('Selected auxiliary head changed')
                x = branch_features(args.output/f'features/seed_{seed}', variant, rows, device, 'test', old_crops)
                auxiliary = CountryHead(x.shape[-1], len(labels)).to(device)
                auxiliary.load_state_dict(checkpoint['model'])
                auxiliary.eval().requires_grad_(False)
                with torch.no_grad():
                    ids, scores = rerank(locked, local_scores(auxiliary, x, 'classwise'), meta['weight'])
                del auxiliary, x, checkpoint
            if not torch.equal(ids.sort(1).values, base_ids.sort(1).values):
                raise ValueError('XAI branch changed the original Top5 pool')
            directory = args.output/f'seed_{seed}/{variant}/test'
            metric = evaluate(directory, ids, scores, y, records, labels, support, dataset['manifest_sha256'], seed)
            metric.update(variant=variant, subsampled=False, selected_by_validation=variant == chosen_variant['variant'])
            atomic_json(directory/'metrics.json', metric)
            results[variant].append(metric)
            if metric['top5_accuracy'] != results['reference_6432'][-1]['top5_accuracy']:
                raise ValueError('Top5 accuracy must remain unchanged')
            diag = tail_diagnostics(metric, read_csv(directory/'per_class.csv'))
            for cohort, values in diag.items():
                diagnostics.append({'variant': variant, 'seed': seed, 'cohort': cohort, **values})
            if variant != 'reference_6432':
                for row in paired_changes(base_ids, ids, y, support, seed):
                    paired.append({'variant': variant, **row})
        del head, local, gx, old_crops, y, global_logits, full, locked, base_ids, base_scores, ids, scores
        torch.cuda.empty_cache()
    summary = [summarize_results(name, metrics) for name, metrics in results.items()]
    comparison = [{'variant': r['variant'], 'metric': field, 'reference_mean': summary[0][field+'_mean'],
        'candidate_mean': r[field+'_mean'], 'change_percentage_points': 100*(r[field+'_mean']-summary[0][field+'_mean'])}
        for r in summary[1:] for field in FIELDS]
    save_csv(args.output/'test_mean_std.csv', summary, list(summary[0]))
    save_csv(args.output/'comparison_five_metrics.csv', comparison, list(comparison[0]))
    save_csv(args.output/'paired_changes.csv', paired, list(paired[0]))
    save_csv(args.output/'tail_precision_recall.csv', diagnostics, list(diagnostics[0]))
    if verify_sources(args.adapted, args.suite, labels, rows, dataset) != proof:
        raise ValueError('Original input changed during XAI experiment')
    atomic_json(args.output/'complete.json', {'plan': plan, 'results': summary, 'selection': selection,
        'head_training_runs': len(BRANCHES)*len(SEEDS), 'original_inputs_unchanged': True,
        'top5_preserved_all_variants': True, 'all_test_images': dataset['split_counts']['test']})
    print(json.dumps({'stage': 'complete', 'selection': selection, 'results': summary}), flush=True)


if __name__ == '__main__':
    main()
