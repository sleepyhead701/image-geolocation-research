"""Compare image geometry and local views under the same StreetCLIP classifier."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch

from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from geobaseline.preprocessing import mask_interface
from .foundation_backbones import download_model
from .foundation_cache import cache_features
from .foundation_suite import DEFAULT_CONFIG
from .foundation_train import test_head, train_head
from .prototype_suite import verify_cache
from .residual_cache import atomic_json
from .streetclip_ablation import KEY, LOGIT_ADJUSTED, SEEDS
from .streetclip_views import clip_views


RECTANGLE = (504, 224)  # 36 × 16 = 576 patches, as in 336 × 336 at patch size 14.


def encode_rectangle(key, images, model, processor, device):
    return clip_views([mask_interface(image) for image in images], model, processor, device, RECTANGLE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior-ablation', 'prepared', 'data-root', 'models-root', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    labels, rows, support, dataset = load_prepared(args.prepared)
    manifest = dataset['manifest_sha256']
    previous = load_json(args.prior_ablation / 'complete.json')
    plan = load_json(args.prior_ablation / 'experiment.json')
    if previous['manifest_sha256'] != manifest or tuple(plan['seeds']) != SEEDS:
        raise ValueError('Prior ablation split or seeds differ')
    reference, = (row for row in previous['results'] if row['variant'] == 'reference_la')
    existing = {}
    for view in ('high', 'local'):
        path = args.prior_ablation / 'features' / view
        meta = verify_cache(path, KEY, manifest)
        if meta['spec']['view']['code_sha256'] != plan['source']['streetclip_views.py']:
            raise ValueError('Prior view cache provenance differs: ' + view)
        existing[view] = (path, meta)
    model_dir = download_model(KEY, args.models_root)
    weights = load_json(model_dir / 'verified_weights.json')
    if any(meta['spec']['weights'] != weights for _, meta in existing.values()):
        raise ValueError('StreetCLIP checkpoint differs from the prior ablation')

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rect_cache = output / 'features' / 'rectangular'
    view_spec = {
        'canvas_width_height': list(RECTANGLE), 'patches': 576, 'position_interpolation': True,
        'geometry_sha256': file_sha256(Path(__file__)),
        'views_sha256': file_sha256(Path(__file__).with_name('streetclip_views.py')),
    }
    rect_meta = cache_features(KEY, model_dir, args.data_root, rows, dataset, rect_cache, device,
                               batch_size=8, workers=4, view_encoder=encode_rectangle, view_spec=view_spec)
    views = {'rectangular_la': (rect_cache, rect_meta), 'square_hr_la': existing['high'],
             'global_local_la': existing['local']}
    validation = []
    for variant, (cache, meta) in views.items():
        for seed in SEEDS:
            directory = output / variant / f'seed_{seed}'
            metrics = train_head(encoder=KEY, head=LOGIT_ADJUSTED, seed=seed, config=DEFAULT_CONFIG,
                                 cache=cache, cache_meta=meta, labels=labels, rows=rows, support=support,
                                 summary=dataset, output=directory, device=device)
            validation.append({'variant': variant, 'seed': seed, 'macro_f1': metrics['macro_f1_supported'],
                               'top1': metrics['top1_accuracy']})
    save_csv(output / 'validation.csv', validation, list(validation[0]))
    summary = [reference]
    for variant, (cache, _) in views.items():
        results = [test_head(directory=output / variant / f'seed_{seed}', cache=cache, labels=labels,
                             rows=rows, support=support, device=device) for seed in SEEDS]
        row = {'variant': variant, 'view': variant.removesuffix('_la'), 'sampling': 'shuffle',
               'test_images': results[0]['samples']}
        for key in ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported'):
            values = [m[key] for m in results]
            row[key + '_mean'], row[key + '_std'] = mean(values), stdev(values)
        for cohort in ('1-19', '20-99', '100-499', '500+'):
            values = [m['cohorts_by_unique_image_count'][cohort]['macro_f1_supported'] for m in results]
            row[f'macro_f1_{cohort}_mean'] = mean(values) if values[0] is not None else None
        summary.append(row)
    save_csv(output / 'test_mean_std.csv', summary, list(reference))
    atomic_json(output / 'complete.json', {'manifest_sha256': manifest, 'seeds': list(SEEDS),
                'head': LOGIT_ADJUSTED['name'], 'prior_ablation': str(args.prior_ablation), 'results': summary})


if __name__ == '__main__':
    main()
