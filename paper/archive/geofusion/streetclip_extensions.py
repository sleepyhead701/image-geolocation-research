"""Controlled classifier, resolution, and lightweight adaptation experiments."""
from __future__ import annotations

import argparse
import csv
from functools import partial
from pathlib import Path
from statistics import mean, stdev
import time

import torch

from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from geobaseline.preprocessing import mask_interface
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, cache_features
from .foundation_suite import DEFAULT_CONFIG
from .foundation_train import test_head, train_head
from .prototype_suite import verify_cache
from .residual_cache import atomic_json
from .streetclip_views import clip_views


SEEDS = (406, 407, 408)
SIZES = {'classifier504': (504, 224), 'resolution672': (672, 294)}
PROBES = [
    ({'name': 'cosine_ce', 'kind': 'cosine', 'loss': 'ce', 'tau': 0.}, 'shuffle'),
    *[({'name': f'cosine_la_tau{tag}', 'kind': 'cosine', 'loss': 'logit_adjusted', 'tau': tau}, 'shuffle')
      for tag, tau in [('025', .25), ('05', .5), ('075', .75), ('1', 1.)]],
    ({'name': 'linear_natural', 'kind': 'linear', 'loss': 'ce', 'tau': 0.}, 'natural_replacement'),
    ({'name': 'linear_crt', 'kind': 'linear', 'loss': 'ce', 'tau': 0.}, 'class_uniform_replacement'),
]


def encode_resolution(key, images, model, processor, device, *, size):
    return clip_views([mask_interface(image) for image in images], model, processor, device, size)


def summarize_results(variant, metrics):
    row = {'variant': variant, 'runs': len(metrics), 'test_images': metrics[0]['samples']}
    for key in ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported'):
        values = [m[key] for m in metrics]
        row[key + '_mean'], row[key + '_std'] = mean(values), stdev(values)
    for group in ('1-19', '20-99', '100-499', '500+'):
        cohorts = [m['cohorts_by_unique_image_count'][group] for m in metrics]
        row[f'samples_{group}'] = cohorts[0]['samples']
        row[f'labels_{group}'] = cohorts[0]['evaluated_labels']
        values = [m['macro_f1_supported'] for m in cohorts]
        row[f'macro_f1_{group}_mean'] = mean(values) if values[0] is not None else None
        row[f'macro_f1_{group}_std'] = stdev(values) if values[0] is not None else None
    return row


def load_probe(directory, cache_meta, labels, manifest, seed, device):
    from .foundation_train import CountryHead

    path = directory / 'best.pt'
    if file_sha256(path) != load_json(directory / 'training_complete.json')['checkpoint_sha256']:
        raise ValueError('Selected head weights changed')
    state = torch.load(path, map_location='cpu', weights_only=True)
    spec = state['spec']
    if (spec['smoke_run'] or spec['manifest_sha256'] != manifest or spec['labels'] != labels
            or spec['cache_fingerprint'] != cache_meta['fingerprint'] or spec['seed'] != seed
            or spec['encoder'] != 'streetclip' or state['dimension'] != cache_meta['dimension']):
        raise ValueError('Head does not match the selected split or feature cache')
    model = CountryHead(state['dimension'], len(labels), spec['head']['kind'], spec['config']['cosine_scale'])
    model.load_state_dict(state['model'])
    return model.to(device).eval(), spec


def benchmark(args, rows, model_dir, device, output):
    """Same images and batch size, timed GPU work including device preprocessing."""
    data = RawImages(args.data_root, [r for r in rows if r['split'] == 'val'][:32])
    images = [data[i][0] for i in range(len(data))]
    model, processor = load_encoder('streetclip', model_dir, device)
    results = []
    for size in SIZES.values():
        for _ in range(2):
            encode_resolution('streetclip', images[:4], model, processor, device, size=size)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        for i in range(0, len(images), 4):
            encode_resolution('streetclip', images[i:i + 4], model, processor, device, size=size)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - began
        results.append({'width': size[0], 'height': size[1], 'patches': size[0] * size[1] // 196,
                        'batch_size': 4, 'images': len(images), 'seconds': seconds,
                        'images_per_second': len(images) / seconds,
                        'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024**3})
    atomic_json(output / 'benchmark.json', {'gpu': torch.cuda.get_device_name(device), 'results': results,
                'timing_scope': 'PIL resize, processor, transfer and encoder; excludes image disk reads',
                'note': 'Single allocation measurement with the same 32 validation images and batch size.'})
    del model
    torch.cuda.empty_cache()


def run_probes(args, prepared, device):
    labels, rows, support, dataset = prepared
    output = args.suite / args.stage
    size = SIZES[args.stage]
    model_dir = download_model('streetclip', args.models_root)
    if args.stage == 'classifier504':
        cache = args.baseline / 'features/rectangular'
        meta = verify_cache(cache, 'streetclip', dataset['manifest_sha256'])
        if meta['spec']['view']['canvas_width_height'] != list(size):
            raise ValueError('Wrong rectangular baseline cache')
    else:
        cache = output / 'features'
        meta = cache_features('streetclip', model_dir, args.data_root, rows, dataset, cache, device,
                              batch_size=8, workers=4,
                              view_encoder=partial(encode_resolution, size=size),
                              view_spec={'canvas_width_height': list(size), 'patches': 1008,
                                         'source_sha256': file_sha256(Path(__file__)),
                                         'views_sha256': file_sha256(Path(__file__).with_name('streetclip_views.py'))})
        if not (output / 'benchmark.json').exists():
            benchmark(args, rows, model_dir, device, output)
    if (meta['images'] != len(rows) or len(labels) != 124
            or meta['spec']['weights'] != load_json(model_dir / 'verified_weights.json')):
        raise ValueError('Expected the complete 124-class StreetCLIP dataset')
    validation = []
    for head, sampling in PROBES:
        # Matched 100-epoch budget, especially for natural versus class-uniform sampling.
        config = dict(DEFAULT_CONFIG, patience=101, train_sampling=sampling)
        for seed in SEEDS:
            directory = output / head['name'] / f'seed_{seed}'
            metrics = train_head(encoder='streetclip', head=head, seed=seed, config=config,
                                 cache=cache, cache_meta=meta, labels=labels, rows=rows, support=support,
                                 summary=dataset, output=directory, device=device)
            validation.append({'variant': head['name'], 'seed': seed,
                               'macro_f1': metrics['macro_f1_supported'], 'top1': metrics['top1_accuracy']})
    save_csv(output / 'validation.csv', validation, list(validation[0]))
    averages = []
    for head, _ in PROBES:
        values = [v for v in validation if v['variant'] == head['name']]
        averages.append({'stage': args.stage, 'variant': head['name'],
                         'macro_f1': mean(v['macro_f1'] for v in values),
                         'top1': mean(v['top1'] for v in values), 'cache': str(cache),
                         'directory': str(output / head['name']), 'width': size[0], 'height': size[1]})
    save_csv(output / 'validation_summary.csv', averages, list(averages[0]))
    selected = max(averages, key=lambda row: (row['macro_f1'], row['top1'], row['variant']))
    atomic_json(output / 'selected_by_validation.json', selected)
    summary = []
    for head, _ in PROBES:
        results = [test_head(directory=output / head['name'] / f'seed_{seed}', cache=cache,
                             labels=labels, rows=rows, support=support, device=device) for seed in SEEDS]
        summary.append(summarize_results(head['name'], results))
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))
    atomic_json(output / 'complete.json', {'manifest_sha256': dataset['manifest_sha256'],
                'selected_by_validation': selected, 'results': summary})


def select_joint(suite):
    candidates = []
    manifests = []
    for stage in SIZES:
        complete = load_json(suite / stage / 'complete.json')
        manifests.append(complete['manifest_sha256'])
        with (suite / stage / 'validation_summary.csv').open() as handle:
            for row in csv.DictReader(handle):
                row.update(macro_f1=float(row['macro_f1']), top1=float(row['top1']),
                           width=int(row['width']), height=int(row['height']))
                candidates.append(row)
    if len(set(manifests)) != 1:
        raise ValueError('Dependent experiments used different splits')
    return max(candidates, key=lambda row: (row['macro_f1'], row['top1'], -row['width'], row['variant']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*SIZES, 'adapt504', 'adapt_selected'])
    for name in ('prepared', 'data-root', 'models-root', 'suite', 'baseline'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    prepared = load_prepared(args.prepared)
    output = args.suite / args.stage
    output.mkdir(parents=True, exist_ok=True)
    plan = {'stage': args.stage, 'manifest_sha256': prepared[3]['manifest_sha256'], 'seeds': list(SEEDS),
            'sizes': {key: list(size) for key, size in SIZES.items()},
            'probes': [{'head': head, 'sampling': sampling} for head, sampling in PROBES],
            'source_sha256': {name: file_sha256(Path(__file__).with_name(name)) for name in
                              ('streetclip_extensions.py', 'streetclip_adapt.py', 'streetclip_views.py',
                               'foundation_train.py', 'foundation_cache.py')},
            'split_counts': prepared[3]['split_counts'], 'unique_images': len(prepared[1]),
            'adaptation': {'rank': 8, 'alpha': 16, 'last_blocks': 2, 'epochs': 6,
                           'lr_head': .0001, 'lr_lora': .0001, 'effective_batch': 32}}
    marker = output / 'experiment.json'
    if marker.exists() and load_json(marker) != plan:
        raise ValueError('Experiment settings changed; use a new suite')
    atomic_json(marker, plan)
    if (output / 'complete.json').exists():
        return
    if args.stage in SIZES:
        run_probes(args, prepared, device)
    else:
        from .streetclip_adapt import run_adaptation
        if args.stage == 'adapt504':
            selected = {'cache': str(args.baseline / 'features/rectangular'),
                        'directory': str(args.baseline / 'rectangular_la'), 'width': 504, 'height': 224}
        else:
            selected = select_joint(args.suite)
        atomic_json(output / 'selected_input.json', selected)
        run_adaptation(args, prepared, selected, plan['adaptation'], device)


if __name__ == '__main__':
    main()
