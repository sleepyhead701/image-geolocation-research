"""Validation-selected linear-LA global heads plus candidate-specific E2 reranking.

Reuse immutable seed-specific LoRA672 global/crop caches. Select tau using only
validation, then evaluate selected variants on the full held-out test split.
The local cosine head and crop pooling match job 23357; the local training LA
uses the same tau as its new linear global head. No encoder is trained here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from .foundation_train import CountryHead
from .residual_cache import atomic_json
from .streetclip_extensions import SEEDS, load_probe, summarize_results
from .streetclip_linear_la import HEADS, tail_diagnostics, validate_adapted_source
from .streetclip_lora_rerank import (
    CONFIG, fit_reranker, five_deltas, paired_changes, split_cache, verify_replay,
)
from .streetclip_lora_xai import relocate
from .streetclip_rerank import WEIGHTS, evaluate, local_scores, rank_report, rerank


LA_HEADS = [dict(h) for h in HEADS if h['tau'] > 0]
FIELDS = ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported',
          'macro_f1_1-19', 'macro_f1_20-99')


def select_tau(validation, expected_seeds=SEEDS):
    """One tau across seeds. This interface deliberately has no test arguments."""
    if not validation:
        raise ValueError('No validation candidates')
    candidates = []
    for tau in sorted({r['tau'] for r in validation}):
        group = [r for r in validation if r['tau'] == tau]
        if len(group) != len(expected_seeds) or {r['seed'] for r in group} != set(expected_seeds):
            raise ValueError('Each tau needs exactly one validation result per seed')
        for row in group:
            if not all(np.isfinite(row[k]) and 0 <= row[k] <= 1 for k in ('val_macro_f1', 'val_top1')):
                raise ValueError('Invalid validation metric')
        candidates.append({'head': group[0]['head'], 'tau': tau,
                           'val_macro_f1_mean': mean(r['val_macro_f1'] for r in group),
                           'val_macro_f1_std': stdev(r['val_macro_f1'] for r in group),
                           'val_top1_mean': mean(r['val_top1'] for r in group)})
    return max(candidates, key=lambda r: (r['val_macro_f1_mean'], r['val_top1_mean'], -r['tau'])), candidates


def separate_output(output, inputs):
    output = output.resolve()
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in inputs):
        raise ValueError('New output must be separate from every source/input directory')


def verify_inputs(linear, adapted, suite, labels, rows, dataset, *, heads=None):
    """Hash all consumed feature arrays, heads and old-reference predictions."""
    heads_to_verify = LA_HEADS if heads is None else heads
    manifest = dataset['manifest_sha256']
    original_plan = load_json(linear/'experiment.json')
    if original_plan['manifest_sha256'] != manifest or original_plan['seeds'] != list(SEEDS):
        raise ValueError('Linear source uses another split or seeds')
    proof = {'linear_experiment_sha256': file_sha256(linear/'experiment.json'), 'seeds': {}}
    for seed in SEEDS:
        adapter = suite/f'lora/seed_{seed}/best.pt'
        adapter_sha = file_sha256(adapter)
        if adapter_sha != load_json(adapter.parent/'complete.json')['checkpoint_sha256']:
            raise ValueError('LoRA adapter checkpoint changed')
        cache = adapted/f'features/seed_{seed}'
        meta = validate_adapted_source(cache, rows, manifest, seed, adapter_sha)
        crop = np.load(cache/'crops.npy', mmap_mode='r')
        if crop.shape != (len(rows), 4, meta['dimension']) or crop.dtype != np.float32:
            raise ValueError('Expected four complete LoRA crop embeddings per image')
        crop_sha = file_sha256(cache/'crops.npy')
        if crop_sha != meta['sha256']['crops.npy']:
            raise ValueError('Crop feature bytes changed')
        view = linear/f'input_views/lora672/seed_{seed}'
        view_meta = load_json(view/'complete.json')
        if (view_meta['spec']['seed'] != seed or view_meta['spec']['checkpoint_sha256'] != adapter_sha
                or view_meta['spec']['manifest_sha256'] != manifest
                or view_meta['spec']['source_cache_fingerprint'] != meta['fingerprint']):
            raise ValueError('Linear head input view belongs to a different encoder')
        for name, source_name in [('features.npy', 'global.npy'), ('paths.json', 'paths.json')]:
            if file_sha256(view/name) != meta['sha256'][source_name]:
                raise ValueError('Linear head input view differs from original adapted features')
        heads = {}
        for head in heads_to_verify:
            directory = linear/f'lora672/{head["name"]}/seed_{seed}'
            path = directory/'best.pt'
            digest = file_sha256(path)
            if digest != load_json(directory/'training_complete.json')['checkpoint_sha256']:
                raise ValueError('Linear head checkpoint changed')
            state = torch.load(path, map_location='cpu', weights_only=True)
            spec = state['spec']
            if (spec['head'] != head or spec['seed'] != seed or spec['labels'] != labels
                    or spec['manifest_sha256'] != manifest or spec['smoke_run']
                    or spec['encoder'] != 'streetclip' or state['dimension'] != meta['dimension']
                    or spec['cache_fingerprint'] != view_meta['fingerprint']
                    or spec['config']['feature_family'] != 'lora672'
                    or spec['config']['adapted_encoder_checkpoint_sha256'] != adapter_sha):
                raise ValueError('Global linear head provenance mismatch')
            heads[head['name']] = {'checkpoint_sha256': digest,
                'validation_metrics_sha256': file_sha256(directory/'validation/metrics.json'),
                'validation_predictions_sha256': file_sha256(directory/'validation/predictions.csv')}
        reference = adapted/f'seed_{seed}/lora_classwise_rerank/test'
        old = load_json(reference/'metrics.json')
        if old['manifest_sha256'] != manifest or old['samples'] != dataset['split_counts']['test'] or old['seed'] != seed:
            raise ValueError('The 64.32% reference is not the identical held-out test')
        proof['seeds'][str(seed)] = {'adapter_sha256': adapter_sha, 'features': meta['sha256'],
            'crops_sha256': crop_sha, 'cache_fingerprint': meta['fingerprint'],
            'global_heads': heads,
            'reference_sha256': {n: file_sha256(reference/n) for n in ('metrics.json', 'predictions.csv')}}
    return proof


def load_global(linear, name, seed, labels, manifest, device):
    directory = linear/f'lora672/{name}/seed_{seed}'
    meta = load_json(linear/f'input_views/lora672/seed_{seed}/complete.json')
    head, spec = load_probe(directory, meta, labels, manifest, seed, device)
    return head.requires_grad_(False), spec, directory


def saved_reference(directory, records, labels, support, device):
    saved = read_csv(directory/'predictions.csv')
    mapping = {r['relative_path']: r for r in saved}
    if len(mapping) != len(saved) or set(mapping) != {r['relative_path'] for r in records}:
        raise ValueError('Reference prediction paths differ from the full test')
    label_ids = {label: i for i, label in enumerate(labels)}
    ids, scores = [], []
    for row in records:
        old = mapping[row['relative_path']]
        if old['true_label'] != labels[int(row['label_id'])]:
            raise ValueError('Reference target labels differ')
        top = [label_ids[label] for label in json.loads(old['top5_labels'])]
        if len(top) != 5 or len(set(top)) != 5 or labels[top[0]] != old['predicted_label']:
            raise ValueError('Invalid reference Top-5')
        ids.append(top)
        scores.append(json.loads(old['top5_scores']))
    ids = torch.tensor(ids, device=device)
    # evaluate() expects logits; log probabilities preserve the original Top-5 probabilities.
    scores = torch.tensor(scores, device=device).clamp_min(1e-30).log()
    targets = torch.tensor([int(r['label_id']) for r in records], device=device)
    measured = rank_report(ids, targets, labels, support)[0]
    expected = load_json(directory/'metrics.json')
    for value in five_deltas(expected, measured).values():
        if abs(value) > 1e-10:
            raise ValueError('Saved old-reference predictions fail five-metric replay')
    return ids, scores


def emit_test(directory, ids, scores, y, records, labels, support, manifest, seed, metadata):
    metric = evaluate(directory, ids, scores, y, records, labels, support, manifest, seed)
    metric.update(metadata, subsampled=False)
    atomic_json(directory/'metrics.json', metric)
    diagnostics = tail_diagnostics(metric, read_csv(directory/'per_class.csv'))
    return metric, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'linear', 'adapted', 'lora-suite', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for name in ('prepared', 'linear', 'adapted', 'lora_suite', 'output'):
        setattr(args, name, relocate(getattr(args, name), args.root))
    separate_output(args.output, [args.prepared, args.linear, args.adapted, args.lora_suite, Path(__file__).parent])
    if not torch.cuda.is_available():
        raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2)
    device = torch.device('cuda')
    labels, rows, support, dataset = load_prepared(args.prepared)
    if (len(labels) != 124 or len(rows) != 49996
            or dataset['split_counts'] != {'train': 34997, 'val': 7495, 'test': 7504}):
        raise ValueError('Use the complete new visual-grouped split')
    proof = verify_inputs(args.linear, args.adapted, args.lora_suite, labels, rows, dataset)
    from . import streetclip_lora_rerank, streetclip_rerank, foundation_train
    plan = {'manifest_sha256': dataset['manifest_sha256'], 'split_counts': dataset['split_counts'],
            'seeds': list(SEEDS), 'heads': LA_HEADS, 'inputs': proof, 'subsampled': False,
            'rerank_config': CONFIG, 'lambda_grid': list(WEIGHTS),
            'source_sha256': {p.name: file_sha256(p) for p in [Path(__file__),
                Path(streetclip_lora_rerank.__file__), Path(streetclip_rerank.__file__), Path(foundation_train.__file__)]},
            'local_head': 'Same cosine head and classwise log-mean-exp pooling as job 23357',
            'training': 'Frozen LoRA encoder/global head; local loss CE(global + 0.5 local + tau log train prior)',
            'selection': 'Per seed: validation epoch/lambda. One tau across seeds: validation mean Macro-F1, Top-1, lower tau.',
            'evaluation': 'Seal both global-only and rerank validation selections before any test evaluation',
            'top5_policy': 'Each reranker preserves its own global Top-5; different tau/global classifiers may differ',
            'xai': 'Not used to train, select crops, choose tau or rerank'}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json') != plan:
        raise ValueError('Experiment changed; use another output directory')
    atomic_json(args.output/'experiment.json', plan)
    if (args.output/'complete.json').exists():
        print(json.dumps({'stage': 'already_complete', 'output': str(args.output)}), flush=True)
        return

    global_validation, rerank_validation = [], []
    # Phase 1 contains train/validation only. Test metrics never enter selection.
    for seed in SEEDS:
        cache = args.adapted/f'features/seed_{seed}'
        gx, crops, y, _ = split_cache(cache, rows, device, 'train')
        vx, vcrops, vy, val_rows = split_cache(cache, rows, device, 'val')
        for setting in LA_HEADS:
            name, tau = setting['name'], setting['tau']
            head, _, source = load_global(args.linear, name, seed, labels, dataset['manifest_sha256'], device)
            with torch.no_grad():
                base, vbase = head(gx), head(vx)
            directory = args.output/f'grid/{name}/seed_{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            replay = verify_replay(vbase, val_rows, source/'validation', labels, support)
            atomic_json(directory/'validation_replay.json', replay)
            validation_metric = rank_report(vbase.topk(5, dim=1).indices, vy, labels, support)[0]
            global_validation.append({'head': name, 'tau': tau, 'seed': seed,
                'val_macro_f1': validation_metric['macro_f1_supported'], 'val_top1': validation_metric['top1_accuracy']})
            provenance = {'manifest_sha256': dataset['manifest_sha256'], 'source_sha256': plan['source_sha256'],
                'cache': proof['seeds'][str(seed)]['cache_fingerprint'],
                'global_head': proof['seeds'][str(seed)]['global_heads'][name]['checkpoint_sha256']}
            selected = fit_reranker(directory, seed, (crops, y, base), (vcrops, vy, vbase),
                labels, support, device, provenance, config=dict(CONFIG, tau=tau))
            rerank_validation.append({'head': name, 'tau': tau, 'seed': seed,
                **{k: selected[k] for k in ('epoch', 'weight', 'val_macro_f1', 'val_top1')}})
            del head, base, vbase
        del gx, crops, y, vx, vcrops, vy
        torch.cuda.empty_cache()
    global_choice, global_grid = select_tau(global_validation)
    rerank_choice, rerank_grid = select_tau(rerank_validation)
    selection = {'global_only': global_choice, 'with_rerank': rerank_choice,
                 'test_used_for_selection': False, 'tau_grid': [h['tau'] for h in LA_HEADS]}
    selection_path = args.output/'selected_by_validation.json'
    if selection_path.exists() and load_json(selection_path) != selection:
        raise ValueError('Sealed validation selection changed')
    atomic_json(selection_path, selection)
    selection_sha = file_sha256(selection_path)
    for name, values in [('global_validation', global_validation), ('rerank_validation', rerank_validation),
                         ('global_validation_mean_std', global_grid), ('rerank_validation_mean_std', rerank_grid)]:
        save_csv(args.output/(name+'.csv'), values, list(values[0]))
    print(json.dumps({'stage': 'validation_selection_sealed', **selection}), flush=True)

    # Phase 2: evaluate only selected taus, plus immutable old reference predictions.
    results = {name: [] for name in ('linear_la_global_selected', 'linear_la_global_at_rerank_tau',
                                     'linear_la_classwise_rerank', 'prior_cosine_la_classwise_rerank')}
    changes, diagnostics = [], []
    for seed in SEEDS:
        gx, crops, y, test_rows = split_cache(args.adapted/f'features/seed_{seed}', rows, device, 'test')
        predictions, scores_by_variant, replay = {}, {}, {}
        for variant, choice in [('linear_la_global_selected', global_choice),
                                ('linear_la_global_at_rerank_tau', rerank_choice)]:
            head, _, source = load_global(args.linear, choice['head'], seed, labels, dataset['manifest_sha256'], device)
            with torch.no_grad():
                base = head(gx)
            replay[choice['head']] = verify_replay(base, test_rows, source/'test', labels, support)
            predictions[variant], scores_by_variant[variant] = rerank(base, None, 0.)
            if variant == 'linear_la_global_at_rerank_tau':
                directory = args.output/f'grid/{choice["head"]}/seed_{seed}'
                meta = load_json(directory/'training_complete.json')
                chosen = torch.load(directory/'best.pt', map_location=device, weights_only=True)
                if chosen['spec'] != meta['spec'] or file_sha256(directory/'best.pt') != meta['checkpoint_sha256']:
                    raise ValueError('Selected local head changed')
                local = CountryHead(crops.shape[-1], len(labels)).to(device)
                local.load_state_dict(chosen['model'])
                local.eval().requires_grad_(False)
                with torch.no_grad():
                    ids, scores = rerank(base, local_scores(local, crops, 'classwise'), meta['weight'])
                if not torch.equal(ids.sort(1).values, predictions[variant].sort(1).values):
                    raise ValueError('Rerank changed its own global Top-5 candidate set')
                predictions['linear_la_classwise_rerank'] = ids
                scores_by_variant['linear_la_classwise_rerank'] = scores
                del local, chosen
            del head, base
        prior = args.adapted/f'seed_{seed}/lora_classwise_rerank/test'
        ids, scores = saved_reference(prior, test_rows, labels, support, device)
        predictions['prior_cosine_la_classwise_rerank'] = ids
        scores_by_variant['prior_cosine_la_classwise_rerank'] = scores
        for variant in results:
            choice = global_choice if variant == 'linear_la_global_selected' else rerank_choice
            metadata = {'variant': variant, 'selection_sha256': selection_sha,
                        'tau': .5 if variant.startswith('prior_') else choice['tau'],
                        'reference_source': str(prior) if variant.startswith('prior_') else None}
            metric, diag = emit_test(args.output/f'seed_{seed}/{variant}/test', predictions[variant],
                scores_by_variant[variant], y, test_rows, labels, support, dataset['manifest_sha256'], seed, metadata)
            results[variant].append(metric)
            for cohort, values in diag.items():
                diagnostics.append({'variant': variant, 'seed': seed, 'cohort': cohort, **values})
        if results['linear_la_global_at_rerank_tau'][-1]['top5_accuracy'] != results['linear_la_classwise_rerank'][-1]['top5_accuracy']:
            raise ValueError('Rerank changed Top-5 accuracy')
        for control in ('linear_la_global_selected', 'linear_la_global_at_rerank_tau', 'prior_cosine_la_classwise_rerank'):
            for row in paired_changes(predictions[control], predictions['linear_la_classwise_rerank'], y, support, seed):
                changes.append({'reference': control, 'variant': 'linear_la_classwise_rerank', **row})
        atomic_json(args.output/f'seed_{seed}/test_replay.json', replay)
        del gx, crops, y, predictions, scores_by_variant, ids, scores
        torch.cuda.empty_cache()
    summary = [summarize_results(variant, values) for variant, values in results.items()]
    comparison = []
    candidate = next(r for r in summary if r['variant'] == 'linear_la_classwise_rerank')
    for reference in (r for r in summary if r is not candidate):
        for field in FIELDS:
            comparison.append({'reference': reference['variant'], 'metric': field,
                'reference_mean': reference[field+'_mean'], 'candidate_mean': candidate[field+'_mean'],
                'change_percentage_points': 100*(candidate[field+'_mean']-reference[field+'_mean'])})
    save_csv(args.output/'test_mean_std.csv', summary, list(summary[0]))
    save_csv(args.output/'comparison_five_metrics.csv', comparison, list(comparison[0]))
    save_csv(args.output/'paired_changes.csv', changes, list(changes[0]))
    save_csv(args.output/'tail_precision_recall.csv', diagnostics, list(diagnostics[0]))
    if verify_inputs(args.linear, args.adapted, args.lora_suite, labels, rows, dataset) != proof:
        raise ValueError('An original input changed during the experiment')
    atomic_json(args.output/'complete.json', {'plan': plan, 'selected_by_validation': selection,
        'local_head_training_runs': len(LA_HEADS)*len(SEEDS), 'results': summary,
        'comparison_five_metrics': comparison, 'original_inputs_unchanged': True,
        'global_replay_passed': True, 'top5_preserved_within_selected_tau': True})
    print(json.dumps({'stage': 'complete', 'selection': selection, 'results': summary}), flush=True)


if __name__ == '__main__':
    main()
