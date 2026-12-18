"""StreetCLIP resolution, local views, sampling controls, and original-head XAI."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, cache_features
from .foundation_suite import DEFAULT_CONFIG
from .foundation_train import HEADS, split_tensors, test_head, train_head
from .prototype_suite import load_reference, verify_cache
from .prototype_xai import explain_case
from .residual_cache import atomic_json
from .streetclip_views import HIGH_SIZE, NATIVE_SIZE, encode_global_local, encode_high_resolution


KEY = 'streetclip'
SEEDS = (406, 407, 408)
LINEAR = next(head for head in HEADS if head['name'] == 'linear_ce')
LOGIT_ADJUSTED = next(head for head in HEADS if head['name'] == 'cosine_la_tau05')


class OriginalClassifier(nn.Module):
    alpha = 0.0

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        return self.head(x)

    def components(self, x):
        logits = self(x)
        return logits, torch.zeros_like(logits)


@torch.inference_mode()
def original_xai(args, base, cache, meta, model_dir, device, output):
    labels, rows, support, _ = base
    seed = 407  # Deployment seed selected on validation by job 10680.
    head, _ = load_reference(args.foundation / KEY / LOGIT_ADJUSTED['name'] / f'seed_{seed}',
                             seed, KEY, labels, meta, device)
    train_x, train_y, train_rows = split_tensors(cache, rows, device, 'train')
    x, y, records = split_tensors(cache, rows, device, 'test')
    truth = y.cpu().numpy()
    sizes = np.array([int(r['unique_images']) for r in support])
    rng = np.random.default_rng(406)
    selected = []
    for low, high in [(1, 19), (20, 99), (100, 499), (500, int(sizes.max()))]:
        classes = np.unique(truth[(sizes[truth] >= low) & (sizes[truth] <= high)])
        for label in rng.permutation(classes)[:3]:
            index = int(rng.choice(np.flatnonzero(truth == label)))
            selected.append((f'{low}_{high}', index))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'case_selection.json', {'seed': seed, 'selection_seed': 406,
                'checkpoint': LOGIT_ADJUSTED['name'], 'uses_prototype': False,
                'selection': 'Stratified by class support, before reading predictions',
                'cases': [{'group': group, 'path': records[i]['relative_path']} for group, i in selected]})
    model, processor = load_encoder(KEY, model_dir, device)
    scorer = OriginalClassifier(head)
    results = []
    for j, (group, i) in enumerate(selected):
        image, _ = RawImages(args.data_root, [records[i]])[0]
        result = explain_case(key=KEY, model=model, processor=processor, scorer=scorer, query=image,
                              train_features=train_x, train_targets=train_y, train_rows=train_rows,
                              test_row=records[i], cached_feature=x[i], data_root=args.data_root,
                              labels=labels, output=output / f'{j+1:02d}_{group}', seed=406 + i)
        results.append({'group': group, **{k: result[k] for k in ('query', 'true_label',
                        'explained_prediction', 'top3_joint_margin_drop', 'random_mean_margin_drop')}})
    save_csv(output / 'summary.csv', results, list(results[0]))
    atomic_json(output / 'complete.json', {'cases': len(results), 'checkpoint_seed': seed,
                'uses_prototype': False, 'test_manifest_sha256': meta['spec']['manifest_sha256']})


def run_ablation(args, prepared, native_cache, native_meta, model_dir, device, output):
    labels, rows, support, dataset = prepared
    if set(load_json(native_cache / 'paths.json')) != {r['relative_path'] for r in rows}:
        raise ValueError('Alternate split does not contain the same images as the verified cache')
    base = load_prepared(args.foundation_prepared)
    if labels != base[0] or {r['relative_path']: (r['sha256'], r['label']) for r in rows} != {
            r['relative_path']: (r['sha256'], r['label']) for r in base[1]}:
        raise ValueError('Alternate split changed image or label provenance')
    views = {'native': (native_cache, native_meta)}
    plan = {
        'split': dataset['manifest_sha256'], 'native_cache': native_meta['fingerprint'],
        'seeds': list(SEEDS), 'backbone': 'StreetCLIP frozen',
        'variants': ['reference_la', 'E1_linear', 'E1_HR_linear', 'E2_linear', 'E3_global_crt', 'E3_local_crt'],
        'source': {file: file_sha256(Path(__file__).with_name(file)) for file in
                   ['streetclip_ablation.py', 'streetclip_views.py', 'foundation_train.py', 'foundation_cache.py']},
    }
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'experiment.json'
    if marker.exists() and load_json(marker) != plan:
        raise ValueError('Ablation plan changed; use a new output directory')
    atomic_json(marker, plan)
    view_specs = {
        'high': (encode_high_resolution, {'canvas': HIGH_SIZE, 'position_interpolation': True}),
        'local': (encode_global_local, {'canvas': NATIVE_SIZE, 'overlap': .30, 'views': 5,
                   'pooling': 'concat global and normalized mean of four local embeddings'}),
    }
    variants = [
        ('reference_la', 'native', LOGIT_ADJUSTED, 'shuffle'),
        ('E1_linear', 'native', LINEAR, 'natural_replacement'),
        ('E3_global_crt', 'native', LINEAR, 'class_uniform_replacement'),
        ('E1_HR_linear', 'high', LINEAR, 'natural_replacement'),
        ('E2_linear', 'local', LINEAR, 'natural_replacement'),
        ('E3_local_crt', 'local', LINEAR, 'class_uniform_replacement'),
    ]
    validations = []
    for name, view, head, sampling in variants:
        if view not in views:
            encoder, spec = view_specs[view]
            cache = output / 'features' / view
            spec = dict(spec, code_sha256=plan['source']['streetclip_views.py'])
            meta = cache_features(KEY, model_dir, args.data_root, rows, dataset, cache, device,
                                  batch_size=8, workers=4, view_encoder=encoder, view_spec=spec)
            views[view] = (cache, meta)
        cache, meta = views[view]
        config = dict(DEFAULT_CONFIG, train_sampling=sampling)
        if head == LINEAR:
            # All CE pairs train with identical step budgets, even if validation plateaus.
            config.update(patience=config['epochs'] + 1)
        for seed in SEEDS:
            directory = output / name / f'seed_{seed}'
            result = train_head(encoder=KEY, head=head, seed=seed, config=config, cache=cache,
                                cache_meta=meta, labels=labels, rows=rows, support=support,
                                summary=dataset, output=directory, device=device)
            validations.append({'variant': name, 'seed': seed, 'macro_f1': result['macro_f1_supported'],
                                'top1': result['top1_accuracy'], 'epoch': result['checkpoint_epoch']})
    save_csv(output / 'validation.csv', validations, list(validations[0]))
    selected = max((name for name, *_ in variants), key=lambda name:
                   (mean(r['macro_f1'] for r in validations if r['variant'] == name),
                    mean(r['top1'] for r in validations if r['variant'] == name)))
    atomic_json(output / 'selected_by_validation.json', {'variant': selected})
    summary = []
    for name, view, _, sampling in variants:
        cache, _ = views[view]
        metrics = [test_head(directory=output / name / f'seed_{seed}', cache=cache, labels=labels,
                             rows=rows, support=support, device=device) for seed in SEEDS]
        result = {'variant': name, 'view': view, 'sampling': sampling, 'test_images': metrics[0]['samples']}
        for key in ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported'):
            values = [m[key] for m in metrics]
            result[key + '_mean'], result[key + '_std'] = mean(values), stdev(values)
        for cohort in ('1-19', '20-99', '100-499', '500+'):
            values = [m['cohorts_by_unique_image_count'][cohort]['macro_f1_supported'] for m in metrics]
            result[f'macro_f1_{cohort}_mean'] = mean(values) if values[0] is not None else None
        summary.append(result)
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))
    atomic_json(output / 'complete.json', {'manifest_sha256': dataset['manifest_sha256'],
                'geographic_independence_verified': False, 'selected_on_validation': selected,
                'results': summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['xai', 'ablation'])
    for name in ('foundation', 'foundation-prepared', 'prepared', 'data-root', 'models-root', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.foundation.resolve()):
        raise ValueError('Choose a separate output directory')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    base = load_prepared(args.foundation_prepared)
    cache = args.foundation / KEY / 'features'
    meta = verify_cache(cache, KEY, base[3]['manifest_sha256'])
    model_dir = download_model(KEY, args.models_root)
    if model_dir is None or load_json(model_dir / 'verified_weights.json') != meta['spec']['weights']:
        raise ValueError('StreetCLIP checkpoint differs from job 10680')
    if (args.output / 'complete.json').exists():
        return
    if args.stage == 'xai':
        original_xai(args, base, cache, meta, model_dir, device, args.output)
    else:
        run_ablation(args, load_prepared(args.prepared), cache, meta, model_dir, device, args.output)


if __name__ == '__main__':
    main()
