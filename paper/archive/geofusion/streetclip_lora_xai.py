"""Direct occlusion explanations for a validation-selected rectangular LoRA model.

Frozen and adapted models use their own fixed top-1 versus runner-up margins.
The maps measure sensitivity to this mask, not semantic or causal attribution.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from geobaseline.preprocessing import FILL, mask_interface
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages
from .prototype_suite import verify_cache
from .prototype_xai import cover_tiles, tile_boxes
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, encode_train, restore_adapters
from .streetclip_extensions import SEEDS, load_probe


def stratified_cases(records, support, seed=406):
    """Choose different true classes before consulting model predictions."""
    sizes = {row['label']: int(row['unique_images']) for row in support}
    rng = np.random.default_rng(seed)
    cases = []
    for group, lo, hi in [('1-19', 1, 19), ('20-99', 20, 99),
                          ('100-499', 100, 499), ('500+', 500, float('inf'))]:
        classes = sorted({r['label'] for r in records if lo <= sizes[r['label']] <= hi})
        for label in rng.permutation(classes)[:3]:
            eligible = [r for r in records if r['label'] == label]
            row = eligible[int(rng.integers(len(eligible)))]
            cases.append({'group': group, 'row': row, 'selection': 'stratified_before_predictions'})
    return cases


def fixed_margin_drops(original, occluded):
    """Keep original target and runner fixed even if an occlusion flips top-1."""
    target, runner = original.topk(2).indices.tolist()
    margin = original[target] - original[runner]
    drops = margin - (occluded[:, target] - occluded[:, runner])
    if not torch.isfinite(drops).all():
        raise ValueError('Non-finite occlusion scores')
    return target, runner, float(margin), drops.detach().cpu().numpy()


def error_cases(records, support, frozen, adapted, used, seed=406):
    """Additional descriptive cases; exclude these from the stratified summary."""
    sizes = {r['label']: int(r['unique_images']) for r in support}
    order = np.random.default_rng(seed).permutation(len(records))
    result = []
    for category, rare_only, fixed in [('rare_fixed', True, True), ('rare_harmed', True, False),
                                      ('any_fixed', False, True), ('any_harmed', False, False)]:
        for i in order:
            row = records[int(i)]
            path = row['relative_path']
            if path in used or (rare_only and sizes[row['label']] > 19):
                continue
            before = frozen[path]['predicted_label'] == row['label']
            after = adapted[path]['predicted_label'] == row['label']
            if (not before and after) if fixed else (before and not after):
                result.append({'group': category, 'row': row, 'selection': 'selected_by_outcome'})
                used.add(path)
                break
    return result


def relocate(path, root):
    path = Path(path)
    previous = Path('/datastore/binhvp/phucdt')
    if path.is_relative_to(previous):
        path = root / path.relative_to(previous)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path leaves the authorized workspace: {path}')
    return path


def validate_prediction(logits, saved, labels):
    probabilities = logits.softmax(0)
    predicted = labels[int(logits.argmax())]
    if predicted != saved['predicted_label']:
        raise ValueError(f'Reloaded model differs from saved prediction: {predicted} versus {saved}')
    ids = [labels.index(label) for label in json.loads(saved['top5_labels'])]
    error = float(np.max(np.abs(probabilities[ids].cpu().numpy() -
                                np.asarray(json.loads(saved['top5_scores'])))))
    if error > .003:
        raise ValueError(f'Reloaded probabilities differ from the original evaluation: {error}')
    return error


@torch.inference_mode()
def explain(case, model, processor, baseline_head, lora_head, labels, device, size,
            output, baseline_prediction, lora_prediction, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    row = case['row']
    query, _ = RawImages(case['data_root'], [row])[0]
    image = mask_interface(query)
    boxes = tile_boxes(image.size)
    layers = [module for module in model.modules() if hasattr(module, 'lora_a')]
    scales = [module.scale for module in layers]

    def logits(images, head):
        values = torch.cat([encode_train(images[i:i + 8], model, processor, device, size)
                            for i in range(0, len(images), 8)])
        return head(values)

    maps, originals = {}, {}
    for name, head in [('frozen', baseline_head), ('lora', lora_head)]:
        for module, scale in zip(layers, scales):
            module.scale = scale if name == 'lora' else 0.
        original = logits([image], head)[0]
        occluded = logits([cover_tiles(image, [box]) for box in boxes], head)
        target, runner, margin, drops = fixed_margin_drops(original, occluded)
        top = np.argsort(-drops, kind='stable')[:3].tolist()
        # The identical random masks compare both models on the same regions.
        rng = np.random.default_rng(seed)
        random = [rng.choice(len(boxes), 3, replace=False).tolist() for _ in range(16)]
        combined = logits([cover_tiles(image, [boxes[i] for i in indices])
                           for indices in [top, *random]], head)
        _, _, _, joint = fixed_margin_drops(original, combined)
        saved = baseline_prediction if name == 'frozen' else lora_prediction
        discrepancy = validate_prediction(original, saved, labels)
        maps[name] = {'predicted_label': labels[target], 'runner_up': labels[runner],
                      'target_id': target, 'runner_id': runner, 'margin': margin,
                      'single_tile_margin_drops': drops.tolist(), 'top3_tiles': top,
                      'top3_joint_margin_drop': float(joint[0]), 'random_tiles': random,
                      'random_joint_margin_drops': joint[1:].tolist(),
                      'random_mean_margin_drop': float(joint[1:].mean()),
                      'prediction_probability_max_difference': discrepancy}
        originals[name] = original

    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout='constrained')
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(f"Input with UI masked | true: {row['label']}")
    axes[0, 0].axis('off')
    bound = max(abs(value) for m in maps.values() for value in m['single_tile_margin_drops'])
    bound = max(bound, 1e-6)
    for ax, name, title in [(axes[1, 0], 'frozen', 'Frozen 672'), (axes[0, 1], 'lora', 'LoRA 672')]:
        m = maps[name]
        ax.imshow(image)
        heat = ax.imshow(np.asarray(m['single_tile_margin_drops']).reshape(4, 6),
                         cmap='coolwarm', vmin=-bound, vmax=bound, alpha=.55,
                         extent=(-.5, image.width-.5, image.height-.5, -.5), interpolation='nearest')
        ax.set_title(f"{title} | {m['predicted_label']} vs {m['runner_up']}")
        ax.axis('off')
        fig.colorbar(heat, ax=ax, shrink=.75, label='Drop in fixed logit margin')
    ids = originals['lora'].topk(5).indices.tolist()
    ids = list(dict.fromkeys([*ids, labels.index(row['label'])]))
    ax = axes[1, 1]
    y = np.arange(len(ids))
    for offset, name, color in [(-.18, 'frozen', '#7C8794'), (.18, 'lora', '#275D88')]:
        probabilities = originals[name].softmax(0)[ids].cpu().numpy() * 100
        ax.barh(y+offset, probabilities, height=.34, label=name, color=color)
    ax.set_yticks(y, [labels[i] + (' [true]' if labels[i] == row['label'] else '') for i in ids])
    ax.invert_yaxis(); ax.set_xlabel('Softmax over 124 labels (%)')
    ax.set_title('LoRA top 5 and ground truth'); ax.legend()
    fig.suptitle(f"StreetCLIP 672 x 294 | seed {seed} | {case['group']}")
    fig.savefig(output/'explanation.png', dpi=150)
    plt.close(fig)
    image.save(output/'input_masked.jpg', quality=92)
    report = {'query': row['relative_path'], 'true_label': row['label'],
              'group': case['group'], 'selection': case['selection'], 'tiles_xyxy': boxes,
              'occlusion_fill_rgb': list(FILL), 'canvas_width_height': list(size),
              'checkpoint_seed': seed, 'frozen': maps['frozen'], 'lora': maps['lora'],
              'interpretation': 'Red means this occlusion reduces the original top-1 versus runner-up margin. '
              'Targets are fixed within each model, but may differ between models. Maps share a color scale '
              'and show local mask sensitivity, not object labels or causal importance. '
              'Top3 regions were selected from the same occlusion measurements, so the joint-mask check '
              'is descriptive. Outcome-selected cases are excluded from the stratified aggregate.'}
    atomic_json(output/'evidence.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--suite', required=True, type=Path)
    parser.add_argument('--models-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    for path in (args.prepared, args.suite, args.models_root, args.output):
        relocate(path, args.root)
    if not torch.cuda.is_available():
        raise RuntimeError('This export requires a Slurm GPU allocation')
    device = torch.device('cuda')
    torch.set_num_threads(4)
    labels, rows, support, dataset = load_prepared(args.prepared)
    if len(labels) != 124 or dataset['split_counts']['test'] != 7504:
        raise ValueError('Expected the complete visual-grouped split with 7504 test images')
    records = [r for r in rows if r['split'] == 'test']
    scores = []
    for seed in SEEDS:
        metrics = load_json(args.suite/f'lora/seed_{seed}/validation/metrics.json')
        scores.append({'seed': seed, 'macro_f1': metrics['macro_f1_supported'],
                       'top1': metrics['top1_accuracy']})
    seed = max(scores, key=lambda r: (r['macro_f1'], r['top1'], -r['seed']))['seed']
    selected = load_json(args.suite/'selected_input.json')
    size = (selected['width'], selected['height'])
    if size != (672, 294):
        raise ValueError('Expected the selected 672 x 294 experiment')
    directory = args.suite/f'lora/seed_{seed}'
    checkpoint = directory/'best.pt'
    checksum = file_sha256(checkpoint)
    if checksum != load_json(directory/'complete.json')['checkpoint_sha256']:
        raise ValueError('LoRA checkpoint checksum changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    spec = state['spec']
    from . import streetclip_adapt
    if spec['source_sha256'] != file_sha256(Path(streetclip_adapt.__file__)):
        raise ValueError('Adapter implementation differs from the training source snapshot')
    initial = spec['initial_head']
    if (spec['manifest_sha256'] != dataset['manifest_sha256'] or spec['size'] != list(size)
            or spec['method'] != 'lora' or spec['seed'] != seed or initial['labels'] != labels):
        raise ValueError('LoRA checkpoint provenance mismatch')
    cache = relocate(selected['cache'], args.root)
    meta = verify_cache(cache, 'streetclip', dataset['manifest_sha256'])
    if meta['fingerprint'] != spec['cache']:
        raise ValueError('Feature cache provenance differs from LoRA initialization')
    baseline_dir = relocate(selected['directory'], args.root)/f'seed_{seed}'
    if file_sha256(baseline_dir/'best.pt') != spec['initial_checkpoint_sha256']:
        raise ValueError('Baseline weights differ from LoRA initialization')
    baseline_head, baseline_spec = load_probe(baseline_dir, meta, labels, dataset['manifest_sha256'], seed, device)
    if baseline_spec != initial:
        raise ValueError('Initial classifier specification changed')
    head = copy.deepcopy(baseline_head)
    head.load_state_dict(state['head']); head.eval()
    model_dir = download_model('streetclip', args.models_root)
    if load_json(model_dir/'verified_weights.json') != meta['spec']['weights']:
        raise ValueError('Pretrained encoder weights differ from training')
    model, processor = load_encoder('streetclip', model_dir, device)
    attach_lora(model, spec['config'])
    restore_adapters(model, state['adapters']); model.eval().requires_grad_(False)

    args.output.mkdir(parents=True, exist_ok=True)
    run = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checksum,
           'checkpoint_epoch': state['epoch'], 'selected_seed': seed, 'validation_candidates': scores,
           'seed_selection': 'Maximum validation Macro-F1 then Top-1 then lower seed',
           'baseline_checkpoint_sha256': spec['initial_checkpoint_sha256'],
           'manifest_sha256': dataset['manifest_sha256'], 'canvas_width_height': list(size),
           'grid': [4, 6], 'random_masks_per_case': 16, 'case_selection_seed': 406,
           'method': 'Direct input occlusion with fixed original top1-versus-runnerup margin',
           'source_sha256': file_sha256(Path(__file__)), 'gpu': torch.cuda.get_device_name(device),
           'scope': 'Illustrative XAI for one validation-selected seed; not a new test score'}
    run_file = args.output/'run.json'
    if run_file.exists() and load_json(run_file) != run:
        raise ValueError('Export plan changed; use a new output directory')
    atomic_json(run_file, run)
    cases = stratified_cases(records, support)
    atomic_json(args.output/'stratified_selection.json',
                {'selection': 'Before loading any test predictions', 'seed': 406,
                 'cases': [{'group': c['group'], 'path': c['row']['relative_path']} for c in cases]})
    baseline_predictions = {r['relative_path']: r for r in read_csv(args.suite/f'baseline/seed_{seed}/test/predictions.csv')}
    lora_predictions = {r['relative_path']: r for r in read_csv(directory/'test/predictions.csv')}
    expected = {r['relative_path'] for r in records}
    if set(baseline_predictions) != expected or set(lora_predictions) != expected:
        raise ValueError('Saved predictions do not cover precisely the new test split')
    used = {c['row']['relative_path'] for c in cases}
    cases += error_cases(records, support, baseline_predictions, lora_predictions, used)
    atomic_json(args.output/'case_selection.json', {'cases': [
        {'group': c['group'], 'selection': c['selection'], 'path': c['row']['relative_path']} for c in cases]})
    reports = []
    for index, case in enumerate(cases, 1):
        row = case['row']
        path = args.root/'data/compressed_dataset'/row['relative_path']
        if file_sha256(path) != row['sha256']:
            raise ValueError('Query image differs from the verified manifest')
        case['data_root'] = args.root/'data/compressed_dataset'
        target = args.output/f'{index:02d}_{case["group"]}'
        # Every invocation is isolated; recomputing a partial case is harmless.
        report = explain(case, model, processor, baseline_head, head, labels, device, size, target,
                         baseline_predictions[row['relative_path']], lora_predictions[row['relative_path']], seed)
        reports.append(report)
        print(json.dumps({'case': index, 'total': len(cases), 'true': report['true_label'],
                          'frozen': report['frozen']['predicted_label'], 'lora': report['lora']['predicted_label']}), flush=True)
    summary = [{'case': i, 'group': r['group'], 'selection': r['selection'], 'query': r['query'],
                'true_label': r['true_label'], 'frozen_prediction': r['frozen']['predicted_label'],
                'lora_prediction': r['lora']['predicted_label'],
                'lora_top3_joint_margin_drop': r['lora']['top3_joint_margin_drop'],
                'lora_random_mean_margin_drop': r['lora']['random_mean_margin_drop']}
               for i, r in enumerate(reports, 1)]
    save_csv(args.output/'summary.csv', summary, list(summary[0]))
    stratified = [r for r in reports if r['selection'] == 'stratified_before_predictions']
    complete = {**run, 'cases': len(reports), 'stratified_cases': len(stratified),
                'outcome_selected_cases': len(reports)-len(stratified),
                'stratified_lora_mean_top3_joint_drop': mean(r['lora']['top3_joint_margin_drop'] for r in stratified),
                'stratified_lora_mean_random_joint_drop': mean(r['lora']['random_mean_margin_drop'] for r in stratified),
                'prediction_reproduction_passed': True,
                'limitation': 'Descriptive mask sensitivity on a small illustrative subset, not independent faithfulness validation.'}
    atomic_json(args.output/'complete.json', complete)
    print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
