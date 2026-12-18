"""Frozen LoRA672 + linear CE global head + candidate-specific E2 reranking.

Train three local cosine heads with ordinary CE (tau=0), keeping the existing
LoRA encoders and linear CE global heads fixed. Seal all validation selections
before test scoring. The earlier LA trials are read-only references.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from .foundation_train import CountryHead
from .residual_cache import atomic_json
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_linear_la import HEADS
from .streetclip_linear_la_rerank import (
    FIELDS, emit_test, load_global, saved_reference, separate_output,
    verify_inputs as verify_linear_inputs,
)
from .streetclip_lora_rerank import CONFIG, fit_reranker, paired_changes, split_cache, verify_replay
from .streetclip_lora_xai import relocate
from .streetclip_rerank import WEIGHTS, local_scores, rerank


CE_HEAD = dict(next(h for h in HEADS if h['name'] == 'linear_ce'))
CE_CONFIG = dict(CONFIG, tau=0.)
GLOBAL = 'linear_ce_global'
RERANK = 'linear_ce_classwise_rerank'
COSINE_REFERENCE = 'prior_cosine_la_classwise_rerank'
LINEAR_REFERENCE = 'prior_linear_la_classwise_rerank'


def verify_inputs(linear, adapted, suite, prior_linear, labels, rows, dataset):
    proof = verify_linear_inputs(linear, adapted, suite, labels, rows, dataset, heads=[CE_HEAD])
    for seed in SEEDS:
        reference = prior_linear/f'seed_{seed}/linear_la_classwise_rerank/test'
        metric = load_json(reference/'metrics.json')
        if (metric['manifest_sha256'] != dataset['manifest_sha256']
                or metric['samples'] != dataset['split_counts']['test'] or metric['seed'] != seed):
            raise ValueError('Linear LA reference uses another split or seed')
        proof['seeds'][str(seed)]['linear_la_reference_sha256'] = {
            name: file_sha256(reference/name) for name in ('metrics.json', 'predictions.csv')}
    return proof


def run_experiment(args, labels, rows, support, dataset, device):
    proof_args = (args.linear, args.adapted, args.lora_suite, args.prior_linear,
                  labels, rows, dataset)
    proof = verify_inputs(*proof_args)
    from . import foundation_train, streetclip_linear_la_rerank, streetclip_lora_rerank, streetclip_rerank
    source_files = [Path(__file__), *(Path(module.__file__) for module in (
        foundation_train, streetclip_linear_la_rerank, streetclip_lora_rerank, streetclip_rerank))]
    plan = {
        'manifest_sha256': dataset['manifest_sha256'], 'split_counts': dataset['split_counts'],
        'seeds': list(SEEDS), 'global_head': CE_HEAD, 'inputs': proof, 'subsampled': False,
        'rerank_config': CE_CONFIG, 'lambda_grid': list(WEIGHTS),
        'source_sha256': {p.name: file_sha256(p) for p in source_files},
        'encoder': 'Existing seed-specific LoRA672 checkpoint from the cosine-LA adaptation; frozen here',
        'local_head': 'Cosine head; four E2 crops; classwise log-mean-exp temperature 1',
        'training': 'Local head only: CE(global linear CE logits + 0.5 * local logits); tau=0',
        'selection': 'Per seed: validation Macro-F1, Top-1, lower lambda, earlier epoch; epoch0/lambda0 included',
        'evaluation': 'Seal all three validation selections before any new test scoring',
        'top5_policy': 'Exactly the five candidates from the frozen linear CE global head',
        'references': {'cosine_la': str(args.adapted), 'linear_la': str(args.prior_linear)},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output/'experiment.json'
    if plan_path.exists() and load_json(plan_path) != plan:
        raise ValueError('Experiment changed; use a separate output directory')
    atomic_json(plan_path, plan)
    if (args.output/'complete.json').exists():
        return load_json(args.output/'complete.json')

    selections = []
    # Train/validation only. New test predictions are not loaded in this phase.
    for seed in SEEDS:
        cache = args.adapted/f'features/seed_{seed}'
        gx, crops, y, _ = split_cache(cache, rows, device, 'train')
        vx, vcrops, vy, val_rows = split_cache(cache, rows, device, 'val')
        head, _, source = load_global(args.linear, CE_HEAD['name'], seed,
                                      labels, dataset['manifest_sha256'], device)
        with torch.no_grad():
            base, vbase = head(gx), head(vx)
        directory = args.output/f'local/seed_{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        replay = verify_replay(vbase, val_rows, source/'validation', labels, support)
        atomic_json(directory/'validation_replay.json', replay)
        selected = fit_reranker(directory, seed, (crops, y, base), (vcrops, vy, vbase),
            labels, support, device, provenance={
                'manifest_sha256': dataset['manifest_sha256'], 'source_sha256': plan['source_sha256'],
                'cache': proof['seeds'][str(seed)]['cache_fingerprint'],
                'global_head': proof['seeds'][str(seed)]['global_heads']['linear_ce']['checkpoint_sha256'],
            }, config=CE_CONFIG)
        selections.append({'seed': seed, **{k: selected[k] for k in (
            'epoch', 'weight', 'val_macro_f1', 'val_top1')}})
        del head, gx, crops, y, vx, vcrops, vy, base, vbase
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    selection = {'global_head': CE_HEAD, 'local_tau': 0., 'per_seed': selections,
                 'test_used_for_selection': False}
    selection_path = args.output/'selected_by_validation.json'
    if selection_path.exists() and load_json(selection_path) != selection:
        raise ValueError('Sealed validation selection changed')
    atomic_json(selection_path, selection)
    selection_sha = file_sha256(selection_path)
    save_csv(args.output/'selected_by_validation.csv', selections, list(selections[0]))
    print(json.dumps({'stage': 'validation_selection_sealed', **selection}), flush=True)

    results = {name: [] for name in (GLOBAL, RERANK, COSINE_REFERENCE, LINEAR_REFERENCE)}
    changes, diagnostics = [], []
    for seed in SEEDS:
        gx, crops, y, test_rows = split_cache(args.adapted/f'features/seed_{seed}', rows, device, 'test')
        head, _, source = load_global(args.linear, CE_HEAD['name'], seed,
                                      labels, dataset['manifest_sha256'], device)
        with torch.no_grad():
            base = head(gx)
        replay = verify_replay(base, test_rows, source/'test', labels, support)
        directory = args.output/f'local/seed_{seed}'
        trained = load_json(directory/'training_complete.json')
        chosen = torch.load(directory/'best.pt', map_location=device, weights_only=True)
        if (chosen['spec'] != trained['spec']
                or file_sha256(directory/'best.pt') != trained['checkpoint_sha256']):
            raise ValueError('Selected CE reranker checkpoint changed')
        local = CountryHead(crops.shape[-1], len(labels)).to(device).eval().requires_grad_(False)
        local.load_state_dict(chosen['model'])
        predictions, scores = {}, {}
        predictions[GLOBAL], scores[GLOBAL] = rerank(base, None, 0.)
        with torch.no_grad():
            predictions[RERANK], scores[RERANK] = rerank(
                base, local_scores(local, crops, 'classwise'), trained['weight'])
        if not torch.equal(predictions[GLOBAL].sort(1).values, predictions[RERANK].sort(1).values):
            raise ValueError('CE reranker changed the global Top-5 candidates')
        references = {
            COSINE_REFERENCE: args.adapted/f'seed_{seed}/lora_classwise_rerank/test',
            LINEAR_REFERENCE: args.prior_linear/f'seed_{seed}/linear_la_classwise_rerank/test',
        }
        for variant, path in references.items():
            predictions[variant], scores[variant] = saved_reference(path, test_rows, labels, support, device)
        for variant in results:
            metadata = {'variant': variant, 'selection_sha256': selection_sha,
                'reference_source': str(references[variant]) if variant in references else None,
                'global_tau': {COSINE_REFERENCE: .5, LINEAR_REFERENCE: .25}.get(variant, 0.),
                'local_epoch': trained['epoch'] if variant == RERANK else None,
                'rerank_weight': trained['weight'] if variant == RERANK else None}
            metric, diag = emit_test(args.output/f'seed_{seed}/{variant}/test', predictions[variant],
                scores[variant], y, test_rows, labels, support, dataset['manifest_sha256'], seed, metadata)
            results[variant].append(metric)
            diagnostics.extend({'variant': variant, 'seed': seed, 'cohort': group, **values}
                               for group, values in diag.items())
        if results[GLOBAL][-1]['top5_accuracy'] != results[RERANK][-1]['top5_accuracy']:
            raise ValueError('CE reranking changed Top-5 accuracy')
        for control in (GLOBAL, COSINE_REFERENCE, LINEAR_REFERENCE):
            changes.extend({'reference': control, 'variant': RERANK, **row}
                for row in paired_changes(predictions[control], predictions[RERANK], y, support, seed))
        atomic_json(args.output/f'seed_{seed}/test_replay.json', replay)
        del gx, crops, y, head, base, local, chosen, predictions, scores
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summary = [summarize_results(variant, values) for variant, values in results.items()]
    candidate = next(r for r in summary if r['variant'] == RERANK)
    comparison = [{'reference': reference['variant'], 'metric': field,
        'reference_mean': reference[field+'_mean'], 'candidate_mean': candidate[field+'_mean'],
        'change_percentage_points': 100*(candidate[field+'_mean']-reference[field+'_mean'])}
        for reference in summary if reference['variant'] != RERANK for field in FIELDS]
    save_csv(args.output/'test_mean_std.csv', summary, list(summary[0]))
    save_csv(args.output/'comparison_five_metrics.csv', comparison, list(comparison[0]))
    save_csv(args.output/'paired_changes.csv', changes, list(changes[0]))
    save_csv(args.output/'tail_precision_recall.csv', diagnostics, list(diagnostics[0]))
    if verify_inputs(*proof_args) != proof:
        raise ValueError('An original input changed during the experiment')
    complete = {'plan': plan, 'selected_by_validation': selection, 'local_head_training_runs': len(SEEDS),
        'results': summary, 'comparison_five_metrics': comparison,
        'original_inputs_unchanged': True, 'global_replay_passed': True,
        'top5_preserved': True}
    atomic_json(args.output/'complete.json', complete)
    print(json.dumps({'stage': 'complete', 'selection': selection, 'results': summary}), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prepared', 'linear', 'adapted', 'lora-suite', 'prior-linear', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for name in ('prepared', 'linear', 'adapted', 'lora_suite', 'prior_linear', 'output'):
        setattr(args, name, relocate(getattr(args, name), args.root))
    separate_output(args.output, [args.prepared, args.linear, args.adapted, args.lora_suite,
                                 args.prior_linear, Path(__file__).parent])
    if not torch.cuda.is_available():
        raise RuntimeError('Request a Slurm MIG GPU')
    torch.set_num_threads(2)
    labels, rows, support, dataset = load_prepared(args.prepared)
    if (len(labels) != 124 or len(rows) != 49996
            or dataset['split_counts'] != {'train': 34997, 'val': 7495, 'test': 7504}):
        raise ValueError('Use the complete new visual-grouped split')
    run_experiment(args, labels, rows, support, dataset, torch.device('cuda'))


if __name__ == '__main__':
    main()
