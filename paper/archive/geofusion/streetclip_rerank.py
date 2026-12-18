"""Rerank the same StreetCLIP Top-5 with mean or class-specific E2 crop pooling."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from geobaseline.evaluation import export_report
from geobaseline.io import file_sha256, load_json, load_prepared, save_csv
from geobaseline.metrics import BUCKETS, summarize
from geobaseline.runtime import seed_everything
from geobaseline.train import save_checkpoint
from .foundation_backbones import download_model
from .foundation_cache import cache_features
from .foundation_train import CountryHead, classifier_loss, split_tensors
from .prototype_suite import load_reference, verify_cache
from .residual_cache import atomic_json
from .streetclip_ablation import KEY, LOGIT_ADJUSTED, SEEDS
from .streetclip_views import NATIVE_SIZE, encode_e2_tiles


METHODS = ('mean', 'classwise')
WEIGHTS = (0., .125, .25, .5, .75, 1., 1.5)
EPOCHS = 60
TRAIN_WEIGHT = .5


def encode_crops(key, images, model, processor, device):
    return encode_e2_tiles(images, model, processor, device).flatten(1)


def local_scores(head, crops, method):
    if method == 'mean':
        return head(crops.mean(dim=1))
    if method != 'classwise':
        raise ValueError('Unknown local pooling method: ' + method)
    n, tiles, dim = crops.shape
    logits = head(crops.reshape(n * tiles, dim)).reshape(n, tiles, -1)
    # Log-mean-exp at temperature 1 lets each country favor a different tile.
    return torch.logsumexp(logits, dim=1) - math.log(tiles)


def rerank(global_logits, local_logits, weight):
    scores, ids = global_logits.topk(5, dim=1)
    if weight:
        scores = scores + weight * local_logits.gather(1, ids)
        order = scores.argsort(dim=1, descending=True, stable=True)
        scores, ids = scores.gather(1, order), ids.gather(1, order)
    return ids, scores


def rank_report(ids, targets, labels, support):
    k = len(labels)
    cm = torch.bincount(targets * k + ids[:, 0], minlength=k * k).reshape(k, k).cpu().numpy()
    matches = ids == targets[:, None]
    c3 = torch.bincount(targets[matches[:, :3].any(1)], minlength=k).cpu().numpy()
    c5 = torch.bincount(targets[matches.any(1)], minlength=k).cpu().numpy()
    metrics, per_class = summarize(cm, c3, c5, 0., labels, support)
    metrics.pop('unweighted_nll')
    return metrics, per_class, cm


@torch.no_grad()
def select_weight(base, local, targets, labels, support):
    grid = []
    for weight in WEIGHTS:
        ids, _ = rerank(base, local, weight)
        metrics, *_ = rank_report(ids, targets, labels, support)
        grid.append((metrics['macro_f1_supported'], metrics['top1_accuracy'], -weight))
    return max(grid)


def fit_local(directory, method, seed, train, val, labels, support, device):
    checkpoint = directory / 'best.pt'
    marker = directory / 'training_complete.json'
    if marker.is_file():
        result = load_json(marker)
        if result['checkpoint_sha256'] != file_sha256(checkpoint):
            raise ValueError('Local checkpoint changed: ' + str(checkpoint))
        return result
    directory.mkdir(parents=True, exist_ok=True)
    x, y, base = train
    vx, vy, vbase = val
    seed_everything(seed, deterministic=True)
    head = CountryHead(x.shape[-1], len(labels)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5)
    counts = torch.tensor([int(row['train']) for row in support], device=device)
    best = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        head.train()
        for ids in torch.randperm(len(y), device=device).split(512):
            optimizer.zero_grad(set_to_none=True)
            logits = base[ids] + TRAIN_WEIGHT * local_scores(head, x[ids], method)
            loss = classifier_loss(logits, y[ids], LOGIT_ADJUSTED['loss'], counts, LOGIT_ADJUSTED['tau'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite reranker loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
            optimizer.step()
        schedule.step()
        head.eval()
        with torch.no_grad():
            rank = select_weight(vbase, local_scores(head, vx, method), vy, labels, support)
        macro, top1, negative_weight = rank
        entry = {'epoch': epoch, 'weight': -negative_weight, 'val_macro_f1': macro, 'val_top1': top1}
        history.append(entry)
        if best is None or rank > best:
            best = rank
            selection = entry
            state = {key: tensor.detach().cpu().clone() for key, tensor in head.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({'stage': 'rerank_epoch', 'method': method, 'seed': seed, **entry}), flush=True)
    save_checkpoint(checkpoint, state)
    save_csv(directory / 'validation_history.csv', history, list(history[0]))
    result = {**selection, 'checkpoint_sha256': file_sha256(checkpoint)}
    atomic_json(marker, result)
    return result


def split_features(native_cache, crop_cache, rows, device, split):
    global_features, targets, records = split_tensors(native_cache, rows, device, split)
    crops, _, _ = split_tensors(crop_cache, rows, device, split)
    return global_features, crops.reshape(len(records), 4, global_features.shape[1]), targets, records


@torch.no_grad()
def evaluate(directory, ids, scores, targets, records, labels, support, manifest, seed):
    metrics, per_class, cm = rank_report(ids, targets, labels, support)
    metrics.update({'manifest_sha256': manifest, 'seed': seed, 'split': 'test',
                    'prediction_score_type': 'softmax conditional on the fixed global Top-5'})
    probabilities = scores.softmax(dim=1).tolist()
    predictions = [{'index': i, 'top_ids': top, 'top_scores': probs}
                   for i, (top, probs) in enumerate(zip(ids.tolist(), probabilities))]
    export_report(directory, metrics, per_class, cm, predictions, records, labels, plots=False)
    return metrics


def paired_rows(predictions, targets, support, seed):
    sizes = torch.tensor([int(r['unique_images']) for r in support], device=targets.device)[targets]
    pairs = (('mean', 'classwise'), ('global', 'mean'), ('global', 'classwise'))
    for lower, upper in pairs:
        before, after = (predictions[name][:, 0] == targets for name in (lower, upper))
        for group, lo, hi in [('all', 1, float('inf')), *BUCKETS]:
            mask = (sizes >= lo) & (sizes <= hi)
            fixed = int((mask & ~before & after).sum())
            harmed = int((mask & before & ~after).sum())
            yield {'seed': seed, 'from': lower, 'to': upper, 'cohort': group, 'samples': int(mask.sum()),
                   'wrong_to_correct': fixed, 'correct_to_wrong': harmed, 'net_correct': fixed - harmed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('foundation', 'foundation-prepared', 'prepared', 'reference', 'data-root', 'models-root', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--global-cache', type=Path, help='Verified rectangular StreetCLIP feature cache')
    parser.add_argument('--crop-cache', type=Path, help='Reuse the complete four-crop E2 cache')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    output = args.output
    inputs = [args.foundation, args.reference, args.global_cache, args.crop_cache]
    if any(output.resolve().is_relative_to(path.resolve()) for path in inputs if path is not None):
        raise ValueError('Choose a separate reranking output directory')
    labels, rows, support, dataset = load_prepared(args.prepared)
    manifest = dataset['manifest_sha256']
    old_labels, old_rows, _, old_dataset = load_prepared(args.foundation_prepared)
    image_inventory = lambda records: {r['relative_path']: (r['sha256'], r['label_id']) for r in records}
    if labels != old_labels or image_inventory(rows) != image_inventory(old_rows):
        raise ValueError('New split changed image or label provenance')
    native_cache = args.foundation / KEY / 'features'
    native_meta = verify_cache(native_cache, KEY, old_dataset['manifest_sha256'])
    global_cache, global_meta = native_cache, native_meta
    if args.global_cache is not None:
        global_cache = args.global_cache
        global_meta = verify_cache(global_cache, KEY, manifest)
        view = global_meta['spec'].get('view', {})
        if view.get('canvas_width_height') != [504, 224] or view.get('patches') != 576:
            raise ValueError('Expected the 504 x 224 rectangular feature cache')
    model_dir = download_model(KEY, args.models_root)
    if load_json(model_dir / 'verified_weights.json') != global_meta['spec']['weights']:
        raise ValueError('StreetCLIP weights differ from the reference')
    references = {seed: args.reference / f'seed_{seed}' for seed in SEEDS}
    heads = {seed: load_reference(path, seed, KEY, labels, global_meta, device, manifest_sha256=manifest)[0]
             for seed, path in references.items()}
    crop_meta = None
    if args.crop_cache is not None:
        crop_meta = verify_cache(args.crop_cache, KEY, manifest)
        view = crop_meta['spec'].get('view', {})
        if (view.get('tiles'), view.get('canvas'), view.get('overlap'), view.get('pooling')) != (4, 336, .30, 'none'):
            raise ValueError('Expected the complete unpooled four-crop E2 cache')
        if crop_meta['spec']['weights'] != global_meta['spec']['weights']:
            raise ValueError('Crop encoder weights differ from the global encoder')
    views = Path(__file__).with_name('streetclip_views.py')
    plan = {'manifest_sha256': manifest, 'native_cache': native_meta['fingerprint'],
            'global_cache': global_meta['fingerprint'],
            'reused_crop_cache': crop_meta['fingerprint'] if crop_meta else None,
            'reference_sha256': {str(seed): file_sha256(path / 'best.pt') for seed, path in references.items()},
            'views_sha256': file_sha256(views), 'source_sha256': file_sha256(Path(__file__)),
            'epochs': EPOCHS, 'methods': list(METHODS), 'weights': list(WEIGHTS), 'train_weight': TRAIN_WEIGHT,
            'selection': 'validation macro F1, then top-1, then lower weight, then earlier epoch'}
    output.mkdir(parents=True, exist_ok=True)
    spec = output / 'experiment.json'
    if spec.exists() and load_json(spec) != plan:
        raise ValueError('Rerank plan changed; use a separate output directory')
    if (output / 'complete.json').is_file():
        return
    atomic_json(spec, plan)
    crop_cache = args.crop_cache or output / 'features' / 'e2_crops'
    view_spec = {'tiles': 4, 'canvas': NATIVE_SIZE, 'overlap': .30, 'pooling': 'none',
                 'code_sha256': plan['views_sha256']}
    if args.crop_cache is None:
        crop_meta = cache_features(KEY, model_dir, args.data_root, rows, dataset, crop_cache, device,
                                  batch_size=8, workers=4, view_encoder=encode_crops, view_spec=view_spec)
    paths = {r['relative_path'] for r in rows}
    for cache, meta in ((global_cache, global_meta), (crop_cache, crop_meta)):
        if meta['images'] != len(rows) or set(load_json(cache / 'paths.json')) != paths:
            raise ValueError('Cache does not cover every unique image in the split')
    if crop_meta['dimension'] != 4 * global_meta['dimension']:
        raise ValueError('Crop and global feature dimensions differ')
    atomic_json(output / 'dataset_coverage.json', {
        'raw_images': dataset['raw_images'], 'unique_images': len(rows),
        'split_counts': dataset['split_counts'], 'num_output_labels': len(labels),
        'manifest_sha256': manifest, 'global_cache': str(global_cache), 'crop_cache': str(crop_cache),
        'feature_cache_reused': args.crop_cache is not None, 'subsampled': False,
        'fit_split': 'train', 'selection_split': 'val', 'evaluation_split': 'test',
    })
    gx, x, y, _ = split_features(global_cache, crop_cache, rows, device, 'train')
    gvx, vx, vy, _ = split_features(global_cache, crop_cache, rows, device, 'val')
    selections = []
    for seed, head in heads.items():
        with torch.no_grad():
            base, vbase = head(gx), head(gvx)
        for method in METHODS:
            directory = output / method / f'seed_{seed}'
            selection = fit_local(directory, method, seed, (x, y, base), (vx, vy, vbase), labels, support, device)
            selections.append({'method': method, 'seed': seed, **selection})
    save_csv(output / 'selected_by_validation.csv', selections, list(selections[0]))
    del gx, x, y, gvx, vx, vy, base, vbase

    gx, x, y, records = split_features(global_cache, crop_cache, rows, device, 'test')
    by_method = {name: [] for name in ('global', *METHODS)}
    changes = []
    with torch.no_grad():
        for seed, head in heads.items():
            base = head(gx)
            rankings = {'global': rerank(base, None, 0.)}
            for selection in (r for r in selections if r['seed'] == seed):
                method = selection['method']
                path = output / method / f'seed_{seed}' / 'best.pt'
                local = CountryHead(x.shape[-1], len(labels)).to(device).eval()
                local.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                rankings[method] = rerank(base, local_scores(local, x, method), selection['weight'])
            candidate_set = rankings['global'][0].sort(dim=1).values
            for method, (ids, scores) in rankings.items():
                if not torch.equal(ids.sort(dim=1).values, candidate_set):
                    raise ValueError('Reranking changed the candidate set')
                result = evaluate(output / method / f'seed_{seed}' / 'test', ids, scores, y,
                                  records, labels, support, manifest, seed)
                by_method[method].append(result)
            changes.extend(paired_rows({name: ids for name, (ids, _) in rankings.items()}, y, support, seed))
    summary = []
    for method, results in by_method.items():
        row = {'method': method, 'test_images': results[0]['samples']}
        for key in ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported'):
            values = [r[key] for r in results]
            row[key + '_mean'], row[key + '_std'] = mean(values), stdev(values)
        for group, *_ in BUCKETS:
            cohort = [r['cohorts_by_unique_image_count'][group] for r in results]
            row[f'test_images_{group}'] = cohort[0]['samples']
            row[f'test_labels_{group}'] = cohort[0]['evaluated_labels']
            values = [r['macro_f1_supported'] for r in cohort]
            row[f'macro_f1_{group}_mean'] = mean(values) if values[0] is not None else None
            row[f'macro_f1_{group}_std'] = stdev(values) if values[0] is not None else None
        summary.append(row)
    save_csv(output / 'test_mean_std.csv', summary, list(summary[0]))
    save_csv(output / 'paired_changes.csv', changes, list(changes[0]))
    atomic_json(output / 'complete.json', {'manifest_sha256': manifest, 'seeds': list(SEEDS), 'results': summary})


if __name__ == '__main__':
    main()
