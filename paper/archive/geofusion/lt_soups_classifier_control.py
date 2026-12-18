"""Change only cRT tau on immutable LT-Soups caches and merged initialization.

The old encoder, local head and rerank lambda are reused exactly. All three
classifiers are selected on validation and sealed before any new test export.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from .cache import canonical_hash
from .foundation_train import CountryHead
from .geobench_train import verify_split, MANIFEST, COUNTS
from .lt_soups_math import atomic_checkpoint
from .lt_soups_train import fit_classifier
from .residual_cache import atomic_json
from .streetclip_crop_experiments import verify_sources, tensors_equal
from .streetclip_extensions import summarize_results
from .streetclip_linear_la_rerank import separate_output, FIELDS
from .streetclip_rerank import evaluate, local_scores, rerank


VERSION = 'lt-soups-classifier-tau05-control-v1'
SEEDS = (406, 407, 408)


def load_weights(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def changed_fields(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        keys = set(before) | set(after)
        return [p for k in sorted(keys) for p in (
            [prefix+k] if k not in before or k not in after else
            changed_fields(before[k], after[k], prefix+k+'.'))]
    return [] if before == after else [prefix.removesuffix('.')]


def validate_control_config(original, config):
    if (changed_fields(original, config) != ['classifier.tau']
            or original['classifier']['tau'] != 1.0 or config['classifier']['tau'] != .5
            or config['seeds'] != list(SEEDS)):
        raise ValueError('Only classifier.tau may change, from 1 to 0.5')


def inventory(directory):
    return {p.relative_to(directory).as_posix():
            {'sha256': file_sha256(p), 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
            for p in sorted(directory.rglob('*')) if p.is_file()}


def source_hashes():
    from . import lt_soups_train, lt_soups_math, foundation_train, streetclip_rerank
    from geobaseline import metrics
    paths = [Path(__file__), *(Path(m.__file__) for m in
             (lt_soups_train, lt_soups_math, foundation_train, streetclip_rerank, metrics))]
    return {p.name: file_sha256(p) for p in paths}


def initialize(args):
    labels, rows, support, summary = verify_split(args.prepared)
    config = load_json(args.config)
    old = load_json(args.source_run/'experiment.json')
    validate_control_config(old['config'], config)
    complete = load_json(args.source_run/'complete.json')
    if (not complete['all_three_seeds_complete'] or complete['test_used_for_selection']
            or not complete['original_baseline_unchanged'] or old['manifest_sha256'] != MANIFEST):
        raise ValueError('Expected completed immutable LT-Soups job 237631')
    baseline_proof = verify_sources(args.baseline, labels, rows, summary)
    if baseline_proof != old['baseline_inputs']:
        raise ValueError('Baseline release differs from original LT-Soups input')
    proof = {}
    for seed in SEEDS:
        d = args.source_run/f'seed_{seed}'
        done = load_json(d/'training_complete.json')
        if file_sha256(d/'inference.pt') != done['inference_sha256']:
            raise ValueError('Original LT-Soups inference bundle changed')
        bundle = load_weights(d/'inference.pt')
        meta = load_json(d/'features/complete.json')
        if (bundle['seed'] != seed or bundle['labels'] != labels or bundle['manifest_sha256'] != MANIFEST
                or bundle['scale'] != 25. or bundle['size'] != [672, 294]
                or meta['images'] != len(rows)
                or load_json(d/'features/paths.json') != [r['relative_path'] for r in rows]):
            raise ValueError('Cache or bundle belongs to another split/seed')
        for name, sha in meta['sha256'].items():
            if file_sha256(d/'features'/name) != sha:
                raise ValueError('Old cache changed: '+name)
        for name, shape in [('global.npy', (len(rows), 768)), ('crops.npy', (len(rows), 4, 768))]:
            x = np.load(d/'features'/name, mmap_mode='r')
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('Incomplete old feature cache')
        merged_sha = file_sha256(d/'merged.pt')
        if (merged_sha != done['selection']['merged_sha256']
                or file_sha256(d/'local/best.pt') != done['selection']['local']['checkpoint_sha256']
                or not tensors_equal(load_weights(d/'local/best.pt')['model'], bundle['local_head'])
                or bundle['lambda'] != done['selection']['local']['weight']):
            raise ValueError('Merged initialization or fixed local head differs')
        proof[str(seed)] = {'bundle_sha256': done['inference_sha256'], 'merged_sha256': merged_sha,
                           'cache_sha256': meta['sha256'], 'local_weight': bundle['lambda'],
                           'local_sha256': file_sha256(d/'local/best.pt')}
    args.output.mkdir(parents=True, exist_ok=True)
    protected = inventory(args.source_run)
    plan = {'version': VERSION, 'config': config, 'changed_fields': ['classifier.tau'],
            'source_run': str(args.source_run), 'source_job_id': '237631',
            'source_experiment_sha256': file_sha256(args.source_run/'experiment.json'),
            'manifest_sha256': MANIFEST, 'split_counts': COUNTS, 'source_inputs': proof,
            'baseline_inputs': baseline_proof, 'source_sha256': source_hashes(),
            'protected_inventory_sha256': canonical_hash(protected),
            'initialization': 'Exact merged.pt head from original run, fresh identical optimizer and EMA',
            'reranker': 'Original local head and original lambda frozen; no retraining or reselection',
            'selection': 'Same classifier validation Macro-F1 then Top-1, including epoch zero; seal all seeds before test'}
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json') != plan:
        raise ValueError('Control resume provenance changed')
    atomic_json(args.output/'protected_source_inventory.json', protected)
    atomic_json(args.output/'experiment.json', plan)
    return config, (labels, rows, support, summary), plan


def global_split(cache, rows, split, device):
    ids = [i for i, r in enumerate(rows) if r['split'] == split]
    records = [rows[i] for i in ids]
    x = torch.from_numpy(np.load(cache/'global.npy', mmap_mode='r')[ids].copy()).to(device)
    y = torch.tensor([int(r['label_id']) for r in records], device=device)
    return x, y, records, ids


def train_seed(args, seed, prepared, config, plan, device):
    labels, rows, support, _ = prepared
    directory = args.output/f'seed_{seed}'
    old = args.source_run/f'seed_{seed}'
    cache = old/'features'
    x, y, _, _ = global_split(cache, rows, 'train', device)
    vx, vy, _, _ = global_split(cache, rows, 'val', device)
    merged = load_weights(old/'merged.pt')
    provenance = {'plan_sha256': canonical_hash(plan), 'source_inputs': plan['source_inputs'][str(seed)],
                  'initialization': 'Original merged.pt head; no tau=1 trained classifier warm start'}
    result = fit_classifier(directory/'classifier', seed, (x, y), (vx, vy), labels, support,
                            config['classifier'], provenance, merged['head'])
    head = load_weights(directory/'classifier/best.pt')['head']
    original_bundle = load_weights(old/'inference.pt')
    seal = {'seed': seed, 'classifier': result, 'source_inputs': plan['source_inputs'][str(seed)],
            'plan_sha256': canonical_hash(plan), 'test_used_for_selection': False,
            'local_head_frozen': True, 'lambda_frozen': original_bundle['lambda']}
    atomic_json(directory/'selection_sealed_before_test.json', seal)
    bundle = dict(original_bundle, head=head,
                  selection_sha256=file_sha256(directory/'selection_sealed_before_test.json'),
                  classifier_control={'version': VERSION, 'tau': .5,
                                      'source_bundle_sha256': plan['source_inputs'][str(seed)]['bundle_sha256']})
    atomic_checkpoint(directory/'inference.pt', bundle)
    done = {'seed': seed, 'plan_sha256': canonical_hash(plan), 'selection': seal,
            'inference_sha256': file_sha256(directory/'inference.pt'), 'test_evaluated': False}
    atomic_json(directory/'training_complete.json', done)
    print({'stage': 'classifier_control_sealed', 'seed': seed, 'epoch': result['epoch'],
           'val_macro_f1': result['val_macro_f1'], 'fixed_lambda': original_bundle['lambda']}, flush=True)
    return done


def evaluate_all(args, prepared, config, plan, device):
    labels, rows, support, summary = prepared
    seals = []
    for seed in SEEDS:
        d = args.output/f'seed_{seed}'
        done = load_json(d/'training_complete.json')
        seal = load_json(d/'selection_sealed_before_test.json')
        if (done['plan_sha256'] != canonical_hash(plan) or done['selection'] != seal
                or seal['test_used_for_selection'] or file_sha256(d/'inference.pt') != done['inference_sha256']):
            raise ValueError('Unsealed classifier control')
        seals.append({'seed': seed, 'selection_sha256': file_sha256(d/'selection_sealed_before_test.json')})
    atomic_json(args.output/'all_seeds_sealed_before_test.json', {'seeds': seals, 'test_used_for_selection': False})
    names = ('baseline_release_6433', 'baseline_release_global', 'ltsoups_tau1_global',
             'ltsoups_tau1_rerank', 'classifier_tau05_global', 'classifier_tau05_fixed_rerank')
    results = {name: [] for name in names}
    for seed in SEEDS:
        d = args.output/f'seed_{seed}'
        old = args.source_run/f'seed_{seed}'
        bundle = load_weights(d/'inference.pt')
        original = load_weights(old/'inference.pt')
        if (not tensors_equal(bundle['deltas'], original['deltas'])
                or not tensors_equal(bundle['local_head'], original['local_head'])
                or bundle['lambda'] != original['lambda']):
            raise ValueError('An encoder/local/lambda setting changed in the control')
        x, y, records, ids = global_split(old/'features', rows, 'test', device)
        crops = torch.from_numpy(np.load(old/'features/crops.npy', mmap_mode='r')[ids].copy()).to(device)
        head = CountryHead(x.shape[1], len(labels), scale=bundle['scale']).to(device).eval()
        local = CountryHead(x.shape[1], len(labels), scale=bundle['scale']).to(device).eval()
        head.load_state_dict(bundle['head']); local.load_state_dict(bundle['local_head'])
        with torch.inference_mode():
            base = head(x)
            global_ids = base.topk(5, dim=1).indices
            ranked, scores = rerank(base, local_scores(local, crops, 'classwise'), bundle['lambda'])
        if not torch.equal(global_ids.sort(1).values, ranked.sort(1).values):
            raise ValueError('Fixed reranker changed its new classifier Top-5')
        results['classifier_tau05_global'].append(evaluate(d/'classifier_tau05_global/test', global_ids,
            base.gather(1, global_ids), y, records, labels, support, MANIFEST, seed))
        results['classifier_tau05_fixed_rerank'].append(evaluate(d/'classifier_tau05_fixed_rerank/test', ranked,
            scores, y, records, labels, support, MANIFEST, seed))
        for name, path in [('baseline_release_6433', args.baseline/f'seed_{seed}/test/metrics.json'),
                           ('baseline_release_global', old/'baseline_release_global/test/metrics.json'),
                           ('ltsoups_tau1_global', old/'ltsoups_global/test/metrics.json'),
                           ('ltsoups_tau1_rerank', old/'ltsoups_rerank/test/metrics.json')]:
            metric = load_json(path)
            if metric['seed'] != seed or metric['manifest_sha256'] != MANIFEST or metric['samples'] != COUNTS['test']:
                raise ValueError('Reference metrics cover another seed or split')
            results[name].append(metric)
    rows_summary = [summarize_results(name, result) for name, result in results.items()]
    comparisons = []
    for row in rows_summary[4:]:
        matched = rows_summary[2 if row['variant'].endswith('_global') else 3]
        for reference in (rows_summary[0], matched):
            for field in FIELDS:
                comparisons.append({'variant': row['variant'], 'reference': reference['variant'], 'metric': field,
                    'reference_mean': reference[field+'_mean'], 'candidate_mean': row[field+'_mean'],
                    'delta_percentage_points': 100*(row[field+'_mean']-reference[field+'_mean'])})
    save_csv(args.output/'test_mean_std.csv', rows_summary, list(rows_summary[0]))
    save_csv(args.output/'comparison_five_metrics.csv', comparisons, list(comparisons[0]))
    protected = load_json(args.output/'protected_source_inventory.json')
    if inventory(args.source_run) != protected:
        raise ValueError('An original LT-Soups artifact changed')
    if verify_sources(args.baseline, labels, rows, summary) != plan['baseline_inputs']:
        raise ValueError('A published baseline artifact changed')
    done = {'version': VERSION, 'plan': plan, 'results': rows_summary, 'all_three_seeds_complete': True,
            'test_used_for_selection': False, 'original_inputs_unchanged': True,
            'training_runs': 3, 'reranker_retrained': False, 'rerank_top5_preserved': True,
            'source_artifacts_verified_unchanged': len(protected)}
    atomic_json(args.output/'complete.json', done)
    print({'stage': 'classifier_control_complete', 'results': rows_summary}, flush=True)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'source-run', 'baseline', 'config', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(); args.root = args.root.resolve()
    for value in vars(args).values():
        if isinstance(value, Path) and not value.resolve().is_relative_to(args.root):
            raise ValueError('Path outside authorized HPC root')
    separate_output(args.output, [args.source_run, args.baseline, args.prepared, args.config, Path(__file__).parent])
    if not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm allocated MIG GPU to match the old CUDA training protocol')
    torch.set_num_threads(2)
    config, prepared, plan = initialize(args)
    device = torch.device('cuda')
    for seed in SEEDS:
        train_seed(args, seed, prepared, config, plan, device)
        torch.cuda.empty_cache()
    evaluate_all(args, prepared, config, plan, device)


if __name__ == '__main__':
    main()
