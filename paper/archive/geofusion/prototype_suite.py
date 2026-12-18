"""Compare train centroids and validation-selected fusion on job 10680 features."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F

from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from geobaseline.train import save_checkpoint
from .foundation_backbones import MODELS, download_model, load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead, evaluate_head, split_tensors
from .prototype_xai import explain_case, select_cases
from .residual_cache import atomic_json


ENCODERS = ('streetclip', 'siglip2', 'dinov2')
SEEDS = (406, 407, 408)
ALPHAS = (0., .1, .2, .35, .5, .75, 1.)
HEAD = 'cosine_la_tau05'


def train_centroids(features, targets, train_rows, support):
    """Use unit-normalized train features, with equal weight within each class."""
    if len(train_rows) != len(features) or any(row['split'] != 'train' for row in train_rows):
        raise ValueError('Prototype fitting requires only manifest train rows')
    if targets.tolist() != [int(row['label_id']) for row in train_rows]:
        raise ValueError('Prototype labels differ from the train manifest')
    counts = torch.bincount(targets, minlength=len(support))
    if counts.tolist() != [int(row['train']) for row in support] or bool((counts == 0).any()):
        raise ValueError('Prototype fitting requires all train images and labels')
    features = F.normalize(features.float(), dim=1)
    centers = torch.stack([features[targets == label].mean(0) for label in range(len(support))])
    if not torch.isfinite(centers).all() or bool((centers.norm(dim=1) < 1e-8).any()):
        raise ValueError('Invalid train centroid')
    return F.normalize(centers, dim=1), counts


class PrototypeFusion(nn.Module):
    def __init__(self, head, centers, scale, alpha):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError('Prototype weight must be in [0, 1]')
        self.head = head
        self.register_buffer('centers', centers)
        self.scale, self.alpha = scale, alpha

    def prototype_scores(self, features):
        return self.scale * F.linear(F.normalize(features, dim=1), self.centers)

    def components(self, features):
        return self.head(features), self.prototype_scores(features)

    def forward(self, features):
        if self.alpha == 0:
            return self.head(features)
        if self.alpha == 1:
            return self.prototype_scores(features)
        head, prototype = self.components(features)
        return (1 - self.alpha) * head + self.alpha * prototype


def verify_cache(cache, key, manifest):
    meta = load_json(cache / 'complete.json')
    spec = meta['spec']
    if spec['smoke_run'] or spec['manifest_sha256'] != manifest or spec['model'] != MODELS[key]:
        raise ValueError('Feature cache differs from the full foundation experiment')
    for name in ('features.npy', 'paths.json'):
        if file_sha256(cache / name) != meta['sha256'][name]:
            raise ValueError(f'Feature cache checksum changed: {cache / name}')
    return meta


def load_reference(directory, seed, key, labels, meta, device, *, manifest_sha256=None):
    path = directory / 'best.pt'
    if file_sha256(path) != load_json(directory / 'training_complete.json')['checkpoint_sha256']:
        raise ValueError(f'Classifier checkpoint checksum changed: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    spec = state['spec']
    if (spec['smoke_run'] or spec['seed'] != seed or spec['encoder'] != key or
            spec['head']['name'] != HEAD or spec['labels'] != labels or
            spec['cache_fingerprint'] != meta['fingerprint'] or
            spec['manifest_sha256'] != (manifest_sha256 or meta['spec']['manifest_sha256']) or
            state['dimension'] != meta['dimension']):
        raise ValueError(f'Classifier provenance mismatch: {path}')
    scale = float(spec['config']['cosine_scale'])
    head = CountryHead(state['dimension'], len(labels), 'cosine', scale).to(device)
    head.load_state_dict(state['model'])
    return head.eval(), scale


def validation_grid(heads, centers, scale, x, y, labels, support):
    rows = []
    for alpha in ALPHAS:
        for seed, head in heads.items():
            model = PrototypeFusion(head, centers, scale, alpha)
            metric, *_ = evaluate_head(model, x, y, labels, support)
            rows.append({'alpha': alpha, 'seed': seed, 'macro_f1': metric['macro_f1_supported'],
                         'top1': metric['top1_accuracy']})
    scores = []
    for alpha in ALPHAS:
        group = [r for r in rows if r['alpha'] == alpha]
        scores.append({'alpha': alpha, 'macro_f1': mean(r['macro_f1'] for r in group),
                       'top1': mean(r['top1'] for r in group)})

    def rank(row):
        return row['macro_f1'], row['top1'], -row['alpha']

    selected = max((row for row in scores if 0 < row['alpha'] < 1), key=rank)
    seed = max((r for r in rows if r['alpha'] == selected['alpha']), key=rank)['seed']
    return rows, {'best_interior_fusion': selected, 'best_including_controls': max(scores, key=rank),
                  'explanation_seed': seed, 'validation_means': scores}


def export_test(model, features, targets, records, labels, support, directory, meta):
    metrics, per_class, cm, predictions = evaluate_head(model, features, targets, labels, support, True)
    metrics.update({'prototype_weight': model.alpha, 'manifest_sha256': meta['spec']['manifest_sha256'],
                    'cache_fingerprint': meta['fingerprint'], 'split': 'test'})
    export_report(directory, metrics, per_class, cm, predictions, records, labels, plots=False)
    return metrics


def summarize_method(key, method, alpha, metrics):
    row = {'encoder': key, 'method': method, 'prototype_weight': alpha, 'runs': len(metrics)}
    for field in ('top1_accuracy', 'top3_accuracy', 'top5_accuracy', 'macro_f1_supported'):
        values = [m[field] for m in metrics]
        row[field + '_mean'] = mean(values)
        row[field + '_std'] = stdev(values) if len(values) > 1 else None
    for name in ('1-19', '20-99', '100-499', '500+'):
        values = [m['cohorts_by_unique_image_count'][name]['macro_f1_supported'] for m in metrics]
        row[f'macro_f1_{name}_mean'] = mean(values) if values[0] is not None else None
    return row


@torch.inference_mode()
def run_encoder(key, args, labels, rows, support, manifest, device, output):
    source = args.foundation / key
    cache = source / 'features'
    meta = verify_cache(cache, key, manifest)
    train_x, train_y, train_rows = split_tensors(cache, rows, device, 'train')
    val_x, val_y, _ = split_tensors(cache, rows, device, 'val')
    centers, counts = train_centroids(train_x, train_y, train_rows, support)
    heads, scales = {}, set()
    for seed in SEEDS:
        heads[seed], scale = load_reference(source / HEAD / f'seed_{seed}', seed, key, labels, meta, device)
        scales.add(scale)
    if len(scales) != 1:
        raise ValueError('Classifier scales differ across seeds')
    scale = scales.pop()
    output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output / 'prototypes.pt', {'centers': centers.cpu(), 'train_counts': counts.cpu(),
                    'scale': scale, 'labels': labels, 'cache_fingerprint': meta['fingerprint'],
                    'manifest_sha256': manifest, 'encoder': key, 'source_split': 'train'})

    grid, selection = validation_grid(heads, centers, scale, val_x, val_y, labels, support)
    save_csv(output / 'validation_grid.csv', grid, list(grid[0]))
    atomic_json(output / 'selected_by_validation.json', selection)
    alpha = selection['best_interior_fusion']['alpha']
    del val_x, val_y

    test_x, test_y, test_rows = split_tensors(cache, rows, device, 'test')
    seed_xai = selection['explanation_seed']
    prototypes = PrototypeFusion(heads[seed_xai], centers, scale, 1.)
    prototype_metrics = export_test(prototypes, test_x, test_y, test_rows, labels, support,
                                    output / 'prototype_only' / 'test', meta)
    control_metrics, fused_metrics, pairs = [], [], []
    for seed, head in heads.items():
        control = PrototypeFusion(head, centers, scale, 0.)
        fused = PrototypeFusion(head, centers, scale, alpha)
        reference = load_json(source / HEAD / f'seed_{seed}' / 'test' / 'metrics.json')
        baseline = export_test(control, test_x, test_y, test_rows, labels, support,
                               output / 'classifier_only' / f'seed_{seed}' / 'test', meta)
        for field in ('top1_accuracy', 'macro_f1_supported'):
            if abs(baseline[field] - reference[field]) > 1e-6:
                raise ValueError(f'Classifier replay differs from job 10680 for {key}/{seed}/{field}')
        control_metrics.append(baseline)
        fused_metrics.append(export_test(fused, test_x, test_y, test_rows, labels, support,
                                         output / 'fusion' / f'seed_{seed}' / 'test', meta))
        b, f = control(test_x).argmax(1), fused(test_x).argmax(1)
        pairs.append({'seed': seed, 'changed': int((b != f).sum().item()),
                      'corrected': int(((b != test_y) & (f == test_y)).sum().item()),
                      'harmed': int(((b == test_y) & (f != test_y)).sum().item())})
    save_csv(output / 'paired_changes.csv', pairs, list(pairs[0]))
    summary = [summarize_method(key, 'classifier_only', 0., control_metrics),
               summarize_method(key, 'prototype_only', 1., [prototype_metrics]),
               summarize_method(key, 'fusion', alpha, fused_metrics)]
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))

    fused = PrototypeFusion(heads[seed_xai], centers, scale, alpha)
    base = heads[seed_xai](test_x).argmax(1)
    cases, counts_by_case = select_cases(test_y, base, fused(test_x).argmax(1), support, seed_xai)
    (output / 'xai').mkdir(exist_ok=True)
    atomic_json(output / 'xai' / 'case_selection.json', {
        'seed': seed_xai, 'categories': counts_by_case,
        'cases': [{'category': category, 'path': test_rows[i]['relative_path']} for category, i in cases],
        'scope': 'Descriptive test examples selected by predeclared outcome categories',
    })
    model_directory = download_model(key, args.models_root)
    if model_directory is None or load_json(model_directory / 'verified_weights.json') != meta['spec']['weights']:
        raise ValueError('Image encoder weights differ from the original feature cache')
    model, processor = load_encoder(key, model_directory, device)
    evidence = []
    for category, i in cases:
        image, _ = RawImages(args.data_root, [test_rows[i]])[0]
        report = explain_case(key=key, model=model, processor=processor, scorer=fused, query=image,
                              train_features=train_x, train_targets=train_y, train_rows=train_rows,
                              test_row=test_rows[i], cached_feature=test_x[i], data_root=args.data_root,
                              labels=labels, output=output / 'xai' / category, seed=seed_xai + i)
        evidence.append({'category': category, **{k: report[k] for k in (
            'query', 'true_label', 'explained_prediction', 'weighted_classifier_margin',
            'weighted_prototype_margin', 'top3_joint_margin_drop', 'random_mean_margin_drop')}})
    if evidence:
        save_csv(output / 'xai' / 'summary.csv', evidence, list(evidence[0]))
    return {'metrics': summary, 'xai_cases': len(evidence), 'selection': selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('foundation', 'prepared', 'data-root', 'models-root', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.foundation = args.foundation.resolve()
    output = args.output.resolve()
    if output.is_relative_to(args.foundation) or args.foundation.is_relative_to(output):
        raise ValueError('Use an output directory separate from the foundation run')
    original = load_json(args.foundation / 'complete.json')
    if original['stage'] != 'complete' or set(original['completed_encoders']) != set(ENCODERS):
        raise ValueError('Expected the completed three-encoder foundation run')
    labels, rows, support, dataset = load_prepared(args.prepared)
    if len(labels) != 124:
        raise ValueError('Expected the full 124-label manifest')
    manifest = dataset['manifest_sha256']
    plan = {'foundation': str(args.foundation), 'manifest_sha256': manifest, 'seeds': list(SEEDS),
            'alphas': list(ALPHAS), 'base_head': HEAD, 'encoders': list(ENCODERS),
            'fit_split': 'train', 'selection_split': 'val',
            'implementation': {name: file_sha256(Path(__file__).with_name(name)) for name in
                               ('prototype_suite.py', 'prototype_xai.py')}}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'experiment.json'
    if plan_path.exists():
        if load_json(plan_path) != plan:
            raise ValueError('Use a fresh output directory for a changed experiment')
    elif any(p.name != '.suite.lock' for p in output.iterdir()):
        raise ValueError('Refusing to use an existing unrelated output')
    else:
        atomic_json(plan_path, plan)
    if (output / 'complete.json').is_file():
        return
    torch.set_num_threads(2)
    device = torch.device(args.device)
    results = {}
    for key in ENCODERS:
        directory = output / key
        marker = directory / 'complete.json'
        if marker.is_file():
            results[key] = load_json(marker)
        else:
            print(f'Prototype and XAI: {key}', flush=True)
            results[key] = run_encoder(key, args, labels, rows, support, manifest, device, directory)
            atomic_json(marker, results[key])
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summary = [row for result in results.values() for row in result['metrics']]
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))
    atomic_json(output / 'complete.json', {'stage': 'complete', 'models': results})


if __name__ == '__main__':
    main()
