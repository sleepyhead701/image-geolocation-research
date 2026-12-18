"""One new cue-supervised StreetCLIP arm; previously completed baselines are read-only."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json
from .durable_json import atomic_json


def validate_config(c):
    from .geobench_train import MANIFEST, COUNTS, LORA, TRAIN
    if c['train_arms'] != ['geographic_cues'] or c['baseline_retraining'] or not c['baseline_read_only']:
        raise ValueError('Only the new cue-supervised arm is authorized; never retrain the baseline')
    if c['seed'] != 406 or c['manifest_sha256'] != MANIFEST or c['split_counts'] != COUNTS:
        raise ValueError('Use the existing paired seed 406 and immutable full split')
    student = c['student']
    if (student['lora'] != LORA or student['global_size'] != [672, 294]
            or any(student[key] != TRAIN[key] for key in ('epochs', 'micro_batch', 'effective_batch', 'tau'))):
        raise ValueError('Student training recipe differs from the completed reference')
    if c['runtime_measurement'] or c['runtime_admission_gate'] or c['internal_execution_timeout'] is not None:
        raise ValueError('This review explicitly excludes timing/budget admission or internal timeouts')
    if c['sample_weighting'] or c['filter_train_images'] or c['consistency'] or c['country_distillation'] or c['ema']:
        raise ValueError('Isolate auxiliary cue supervision from other algorithm changes')
    if c['automatic_next_job'] or c['automatic_resubmission'] or c['slurm']['requeue'] or c['slurm']['dependency']:
        raise ValueError('No job chains, dependencies or automatic retries')
    if c['auxiliary_loss']['head_lr'] != TRAIN['lr_head'] or c['auxiliary_loss']['weight'] <= 0:
        raise ValueError('Unexpected auxiliary-head recipe')
    if (c['slurm']['job_name'] != 'phuc_geo_cues' or c['slurm']['gpu'] != '2g.35gb:1'
            or c['minimum_break_hours'] != 4 or not c['submission_requires_explicit_user_review']):
        raise ValueError('Keep the reviewed single-MIG sharing and approval policy')
    root = Path(c['root']).resolve()
    for key in ('source', 'output', 'prepared', 'data_root', 'models_root', 'baseline', 'secondary_reference', 'cue_bank'):
        if not Path(c[key]).resolve().is_relative_to(root):
            raise ValueError('Path leaves the project root: ' + key)
    output = Path(c['output']).resolve()
    for key in ('baseline', 'secondary_reference'):
        reference = Path(c[key]).resolve()
        if output == reference or output.is_relative_to(reference) or reference.is_relative_to(output):
            raise ValueError('Output must be separate from every completed reference')


def setup(c):
    from .geobench_train import verify_split, HEAD, WARMUP, LORA, TRAIN
    from .foundation_backbones import download_model
    validate_config(c)
    labels, rows, support, summary = verify_split(Path(c['prepared']))
    reference = Path(c['baseline'])
    old = load_json(reference / 'plan.json')
    if any(old[key] != expected for key, expected in
           [('head', HEAD), ('warmup', WARMUP), ('lora', LORA), ('global_training', TRAIN), ('seed', c['seed'])]):
        raise ValueError('Reference baseline is not the matched original recipe')
    for key in ('baseline', 'secondary_reference'):
        m = load_json(Path(c[key]) / 'test/metrics.json')
        if m['samples'] != 7504 or m['seed'] != 406 or m['manifest_sha256'] != c['manifest_sha256']:
            raise ValueError('Read-only reference has another seed/split: ' + key)
    warm_path = reference / 'warmup/best.pt'
    if file_sha256(warm_path) != load_json(reference / 'warmup/training_complete.json')['checkpoint_sha256']:
        raise ValueError('Frozen-encoder warm-up bytes changed')
    warm = torch.load(warm_path, map_location='cpu', weights_only=True)
    if warm['spec']['head'] != HEAD or warm['spec']['seed'] != c['seed']:
        raise ValueError('Only the original frozen-encoder warm-up head may be reused')
    native = download_model('streetclip', Path(c['models_root']))
    if load_json(native / 'verified_weights.json') != old['native_weights']:
        raise ValueError('Pinned pretrained StreetCLIP differs from the baseline')
    return labels, rows, support, summary, warm, native


def protect_references(c):
    result = {}
    for key in ('baseline', 'secondary_reference'):
        root = Path(c[key])
        paths = [root / 'test/metrics.json', root / 'test/predictions.csv', root / 'inference.pt']
        if key == 'baseline':
            paths += [root / 'warmup/best.pt', root / 'warmup/training_complete.json', root / 'plan.json']
        result[key] = {p.relative_to(root).as_posix(): file_sha256(p) for p in paths}
    return result


def fit(c):
    from geobaseline.runtime import seed_everything
    from .foundation_train import CountryHead
    from .foundation_backbones import load_encoder
    from .geobench_train import TRAIN, LORA
    from .geographic_cues import CueSupervision, validate_label_arrays
    from .osv_adapt import train_global
    from .streetclip_adapt import attach_lora, restore_adapters
    from .streetclip_lora_rerank import build_cache, cache_fingerprint, split_cache, fit_reranker
    labels, rows, support, summary, warm, native = setup(c)
    device = torch.device('cuda')
    root = Path(c['output'])
    output = root / 'geographic_cues'
    output.mkdir(parents=True, exist_ok=True)
    meta = load_json(root / 'labels/complete.json')
    archive = root / 'labels/train_cues.npz'
    if meta['archive_sha256'] != file_sha256(archive):
        raise ValueError('Committed pseudo-label archive changed')
    train = [r for r in rows if r['split'] == 'train']
    with np.load(archive, allow_pickle=False) as data:
        targets, mask = data['targets'].copy(), data['mask'].copy()
        validate_label_arrays(data['paths'].tolist(), targets, mask, train, data['cue_ids'].tolist())
    head = CountryHead(warm['dimension'], len(labels)).to(device)
    head.load_state_dict(warm['model'])
    seed_everything(c['seed'], True)
    model, processor = load_encoder('streetclip', native, device)
    attach_lora(model, LORA)
    cues = CueSupervision(warm['dimension'], targets, mask, seed=c['seed'],
        weight=c['auxiliary_loss']['weight'], provenance={'label_archive_sha256': meta['archive_sha256'],
            'label_fingerprint': meta['fingerprint'], 'cue_ids': meta['cue_ids']}).to(device)
    plan = {'seed': c['seed'], 'manifest_sha256': c['manifest_sha256'], 'global_training': TRAIN,
            'lora': LORA, 'cue_supervision': cues.specification(),
            'warmup_sha256': file_sha256(Path(c['baseline']) / 'warmup/best.pt'),
            'initialization': c['warmup_policy'], 'baseline_retrained': False,
            'test_used_for_selection': False, 'source_sha256': c['implementation_sha256']}
    if (output / 'plan.json').exists() and load_json(output / 'plan.json') != plan:
        raise ValueError('Single-arm resume recipe changed')
    atomic_json(output / 'plan.json', plan)
    weights = load_json(native / 'verified_weights.json')
    chosen = train_global(output / 'global', c['seed'], model, head, processor,
        Path(c['data_root']), rows, labels, support, device,
        {'manifest_sha256': c['manifest_sha256'], 'lora': LORA, 'labels': labels,
         'warmup_sha256': plan['warmup_sha256'], 'native_weights': weights}, TRAIN, cue_supervision=cues)
    state = torch.load(output / 'global/best.pt', map_location=device, weights_only=True)
    head.load_state_dict(state['head'])
    restore_adapters(model, state['adapters'])
    model.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    spec = cache_fingerprint(rows, c['manifest_sha256'], chosen['checkpoint_sha256'], weights, c['seed'])
    cache = build_cache(output / 'features', rows, Path(c['data_root']), model, processor, device, spec, workers=2)
    del model, processor, state, cues
    torch.cuda.empty_cache()
    gx, cx, y, _ = split_cache(output / 'features', rows, device, 'train')
    vx, vc, vy, _ = split_cache(output / 'features', rows, device, 'val')
    with torch.no_grad():
        base, vbase = head(gx), head(vx)
    local = fit_reranker(output / 'local', c['seed'], (cx, y, base), (vc, vy, vbase), labels, support,
        device, {'manifest_sha256': c['manifest_sha256'],
                 'global_checkpoint_sha256': chosen['checkpoint_sha256'], 'cache': cache['fingerprint']})
    atomic_json(output / 'selection_sealed_before_test.json', {'seed': c['seed'], 'global': chosen,
        'local': local, 'manifest_sha256': c['manifest_sha256'], 'test_used_for_selection': False})


def evaluate(c):
    from .foundation_train import CountryHead
    from .geobench_train import verify_split, LORA
    from .lt_soups_math import atomic_checkpoint
    from .streetclip_lora_rerank import split_cache, five_deltas
    from .streetclip_rerank import evaluate as export_metrics, local_scores, rerank
    labels, rows, support, summary = verify_split(Path(c['prepared']))
    output = Path(c['output']) / 'geographic_cues'
    seal = load_json(output / 'selection_sealed_before_test.json')
    if seal['test_used_for_selection'] or seal['manifest_sha256'] != c['manifest_sha256']:
        raise ValueError('Unsealed validation selection')
    for path, digest in ((output / 'global/best.pt', seal['global']['checkpoint_sha256']),
                         (output / 'local/best.pt', seal['local']['checkpoint_sha256'])):
        if file_sha256(path) != digest:
            raise ValueError('Selected checkpoint changed')
    state = torch.load(output / 'global/best.pt', map_location='cpu', weights_only=True)
    local_state = torch.load(output / 'local/best.pt', map_location='cpu', weights_only=True)
    cache = load_json(output / 'features/complete.json')
    for name, digest in cache['sha256'].items():
        if file_sha256(output / 'features' / name) != digest:
            raise ValueError('Feature cache bytes changed')
    device = torch.device('cuda')
    head = CountryHead(cache['dimension'], len(labels)).to(device).eval()
    local = CountryHead(cache['dimension'], len(labels)).to(device).eval()
    head.load_state_dict(state['head'])
    local.load_state_dict(local_state['model'])
    gx, cx, y, records = split_cache(output / 'features', rows, device, 'test')
    with torch.inference_mode():
        scores = head(gx)
        global_values, global_ids = scores.topk(5, dim=1)
        ids, values = rerank(scores, local_scores(local, cx, 'classwise'), seal['local']['weight'])
    if not torch.equal(global_ids.sort(1).values, ids.sort(1).values):
        raise ValueError('Reranker changed the global Top-5 candidate pool')
    export_metrics(output / 'global_test', global_ids, global_values, y, records, labels, support,
                   c['manifest_sha256'], c['seed'])
    metrics = export_metrics(output / 'test', ids, values, y, records, labels, support,
                             c['manifest_sha256'], c['seed'])
    atomic_checkpoint(output / 'inference.pt', {'head': state['head'], 'adapters': state['adapters'],
        'local_head': local_state['model'], 'cue_head': state['cue_head'], 'labels': labels,
        'lambda': seal['local']['weight'], 'lora': LORA, 'size': [672, 294], 'crop_size': 336,
        'native_weights': state['spec']['native_weights'], 'manifest_sha256': c['manifest_sha256'],
        'seed': c['seed'], 'training_objective': 'country_LA_CE_plus_masked_geographic_cues',
        'cue_head_used_for_country_inference': False})
    comparison = {'seed': c['seed'], 'pilot_single_seed': True, 'baseline_retrained': False,
                  'candidate': metrics, 'test_used_for_selection': False, 'references': {}}
    for key in ('baseline', 'secondary_reference'):
        reference = load_json(Path(c[key]) / 'test/metrics.json')
        comparison['references'][key] = {'path': c[key], 'metrics': reference,
                                         'delta_percentage_points': five_deltas(reference, metrics)}
    atomic_json(Path(c['output']) / 'comparison.json', comparison)
    atomic_json(output / 'complete.json', {'metrics': metrics, 'selection': seal,
        'inference_sha256': file_sha256(output / 'inference.pt')})


def run(c):
    from .geographic_cue_teacher import prepare_labels
    from .lt_soups_recovery import sharing_guard
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit() or os.environ.get('SLURM_JOB_NAME') != 'phuc_geo_cues':
        raise RuntimeError('Use the reviewed single Slurm allocation')
    sharing_guard(Path(c['root']), job)
    output = Path(c['output'])
    output.mkdir(parents=True, exist_ok=True)
    for name, digest in c['implementation_sha256'].items():
        if file_sha256(Path(c['source']) / name) != digest:
            raise ValueError('Reviewed implementation changed: ' + name)
    labels, rows, support, summary, warm, native = setup(c)
    protected = protect_references(c)
    protected_path = output / 'protected_references.json'
    if protected_path.exists() and load_json(protected_path) != protected:
        raise ValueError('A completed reference changed since the previous attempt')
    atomic_json(protected_path, protected)
    status = {'job_id': job, 'state': 'running', 'seed': c['seed'],
              'train_arms': ['geographic_cues'], 'baseline_retrained': False,
              'automatic_next_job': False, 'requeue': False}
    began = time.monotonic()
    steps = [('label_train_cues', lambda: prepare_labels(c, rows, load_json(c['cue_bank']),
                                                     native_student=native, device=torch.device('cuda'))),
             ('fit_geographic_cues', lambda: fit(c)), ('test_geographic_cues', lambda: evaluate(c))]
    try:
        for stage, action in steps:
            status['stage'] = stage
            atomic_json(output / 'status.json', status)
            action()
        if protect_references(c) != protected:
            raise ValueError('A read-only baseline reference changed')
        status.update(state='complete', elapsed_seconds=time.monotonic() - began,
                      reference_inputs_unchanged=True)
        atomic_json(output / 'complete.json', status)
    except Exception as error:
        status.update(state='failed', error=str(error))
        raise
    finally:
        atomic_json(output / 'status.json', status)


def main():
    from . import osv_adapt, streetclip_lora_rerank
    from .lt_soups_math import atomic_checkpoint
    osv_adapt.save_checkpoint = atomic_checkpoint
    streetclip_lora_rerank.save_checkpoint = atomic_checkpoint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    c = load_json(args.config)
    validate_config(c)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Use one Slurm-allocated GPU')
    run(c)


if __name__ == '__main__':
    main()
