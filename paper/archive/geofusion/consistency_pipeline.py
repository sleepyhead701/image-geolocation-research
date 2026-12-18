"""Paired original LoRA/rerank baseline and photometric consistency pilot."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .durable_json import atomic_json


def forecast_seconds(probe_seconds, samples, original_six_epoch_seconds):
    if samples < 32 or len(probe_seconds) != 2 or any(not math.isfinite(x) or x <= 0 for x in probe_seconds):
        raise ValueError('Need both timed train-only branches')
    # Six full epochs in both arms. Floor at 3x the observed original six-epoch
    # baseline (1x baseline + 2x two-view consistency), then 50% margin and 3h
    # for validation, two five-view caches, rerank heads, scoring and startup.
    train = sum(probe_seconds) / samples * 34997 * 6
    return 1.5 * max(train, 3 * original_six_epoch_seconds) + 3 * 3600


def setup(c):
    import torch
    from geobaseline.io import load_json, file_sha256
    from .geobench_train import verify_split, HEAD, WARMUP, LORA, TRAIN
    from .foundation_backbones import download_model
    labels, rows, support, summary = verify_split(Path(c['prepared']))
    old = load_json(Path(c['baseline']) / 'plan.json')
    if old['head'] != HEAD or old['lora'] != LORA or old['global_training'] != TRAIN or old['warmup'] != WARMUP:
        raise ValueError('Original baseline recipe changed')
    if c['seed'] != 406 or old['seed'] != c['seed'] or c['arms'] != ['baseline', 'consistency']:
        raise ValueError('This allocation is the predeclared paired single-seed pilot')
    warm = torch.load(Path(c['baseline']) / 'warmup/best.pt', map_location='cpu', weights_only=True)
    meta = load_json(Path(c['baseline']) / 'warmup/training_complete.json')
    if file_sha256(Path(c['baseline']) / 'warmup/best.pt') != meta['checkpoint_sha256']:
        raise ValueError('Warm-up checkpoint bytes changed')
    if warm['spec']['head'] != HEAD or warm['spec']['seed'] != c['seed']:
        raise ValueError('Only the original frozen-encoder warm-up may be reused')
    native = download_model('streetclip', Path(c['models_root']))
    if load_json(native / 'verified_weights.json') != old['native_weights']:
        raise ValueError('Use the same original StreetCLIP weights')
    return labels, rows, support, summary, warm, native


def initial_model(c, labels, warm, native, device):
    from geobaseline.runtime import seed_everything
    from .foundation_train import CountryHead
    from .foundation_backbones import load_encoder
    from .streetclip_adapt import attach_lora
    from .geobench_train import LORA
    head = CountryHead(warm['dimension'], len(labels)).to(device)
    head.load_state_dict(warm['model'])
    # Match the original geobench initialization order exactly.
    seed_everything(c['seed'], True)
    model, processor = load_encoder('streetclip', native, device)
    attach_lora(model, LORA)
    return model, processor, head


def prepare_arm(c, arm):
    import torch
    from geobaseline.io import load_json, file_sha256
    from .geobench_train import TRAIN, LORA
    from .osv_adapt import train_global
    from .streetclip_adapt import encode_train, restore_adapters
    from .streetclip_lora_rerank import build_cache, cache_fingerprint, split_cache, fit_reranker
    labels, rows, support, summary, warm, native = setup(c)
    device = torch.device('cuda')
    model, processor, head = initial_model(c, labels, warm, native, device)
    output = Path(c['output']) / arm
    output.mkdir(parents=True, exist_ok=True)
    consistency = c['consistency'] if arm == 'consistency' else None
    plan = {'seed': c['seed'], 'arm': arm, 'manifest_sha256': summary['manifest_sha256'],
            'global_training': TRAIN, 'lora': LORA, 'consistency': consistency,
            'initialization': 'Pinned official StreetCLIP, fresh zero-B LoRA, original frozen-encoder warm-up head',
            'warmup_sha256': file_sha256(Path(c['baseline']) / 'warmup/best.pt'),
            'source_sha256': c['implementation_sha256'], 'test_used_for_selection': False,
            'no_distillation': True, 'no_ema': True, 'pilot_single_seed': True}
    if (output / 'plan.json').exists() and load_json(output / 'plan.json') != plan:
        raise ValueError('Paired pipeline plan changed')
    atomic_json(output / 'plan.json', plan)
    weights = load_json(native / 'verified_weights.json')
    selected = train_global(output / 'global', c['seed'], model, head, processor,
        Path(c['data_root']), rows, labels, support, device,
        {'manifest_sha256': summary['manifest_sha256'], 'lora': LORA, 'labels': labels,
         'warmup_sha256': plan['warmup_sha256'], 'native_weights': weights}, TRAIN, consistency=consistency)
    state = torch.load(output / 'global/best.pt', map_location=device, weights_only=True)
    head.load_state_dict(state['head'])
    restore_adapters(model, state['adapters'])
    model.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    spec = cache_fingerprint(rows, summary['manifest_sha256'], selected['checkpoint_sha256'], weights, c['seed'])
    meta = build_cache(output / 'features', rows, Path(c['data_root']), model, processor, device, spec, workers=2)
    del model, processor, state
    torch.cuda.empty_cache()
    gx, cx, y, _ = split_cache(output / 'features', rows, device, 'train')
    vx, vc, vy, _ = split_cache(output / 'features', rows, device, 'val')
    with torch.no_grad():
        base, vbase = head(gx), head(vx)
    local = fit_reranker(output / 'local', c['seed'], (cx, y, base), (vc, vy, vbase), labels, support,
        device, {'manifest_sha256': summary['manifest_sha256'],
                 'global_checkpoint_sha256': selected['checkpoint_sha256'], 'cache': meta['fingerprint']})
    seal = {'seed': c['seed'], 'arm': arm, 'global': selected, 'local': local,
            'manifest_sha256': summary['manifest_sha256'], 'test_used_for_selection': False}
    atomic_json(output / 'selection_sealed_before_test.json', seal)
    print(json.dumps({'stage': 'arm_sealed', 'arm': arm, 'selected_global_epoch': selected['selected_epoch'],
                      'local_weight': local['weight']}), flush=True)


def test_arm(c, arm):
    import torch
    from geobaseline.io import load_json, file_sha256
    from .geobench_train import verify_split, LORA
    from .foundation_train import CountryHead
    from .lt_soups_math import atomic_checkpoint
    from .streetclip_lora_rerank import split_cache
    from .streetclip_rerank import evaluate, local_scores, rerank
    for name in c['arms']:
        seal = load_json(Path(c['output']) / name / 'selection_sealed_before_test.json')
        if seal['test_used_for_selection']:
            raise ValueError('Unsealed validation selection')
    labels, rows, support, summary = verify_split(Path(c['prepared']))
    output = Path(c['output']) / arm
    seal = load_json(output / 'selection_sealed_before_test.json')
    for path, expected in ((output / 'global/best.pt', seal['global']['checkpoint_sha256']),
                           (output / 'local/best.pt', seal['local']['checkpoint_sha256'])):
        if file_sha256(path) != expected:
            raise ValueError('Sealed checkpoint changed')
    global_state = torch.load(output / 'global/best.pt', map_location='cpu', weights_only=True)
    local_state = torch.load(output / 'local/best.pt', map_location='cpu', weights_only=True)
    meta = load_json(output / 'features/complete.json')
    if any(file_sha256(output / 'features' / n) != sha for n, sha in meta['sha256'].items()):
        raise ValueError('Feature bytes changed after validation')
    device = torch.device('cuda')
    head = CountryHead(meta['dimension'], len(labels)).to(device).eval()
    local = CountryHead(meta['dimension'], len(labels)).to(device).eval()
    head.load_state_dict(global_state['head'])
    local.load_state_dict(local_state['model'])
    gx, cx, y, records = split_cache(output / 'features', rows, device, 'test')
    with torch.inference_mode():
        scores = head(gx)
        global_values, global_ids = scores.topk(5, dim=1)
        ids, values = rerank(scores, local_scores(local, cx, 'classwise'), seal['local']['weight'])
    if not torch.equal(global_ids.sort(1).values, ids.sort(1).values):
        raise ValueError('Reranking changed the candidate set')
    evaluate(output / 'global_test', global_ids, global_values, y, records, labels, support,
             summary['manifest_sha256'], c['seed'])
    metrics = evaluate(output / 'test', ids, values, y, records, labels, support,
                       summary['manifest_sha256'], c['seed'])
    atomic_checkpoint(output / 'inference.pt', {'head': global_state['head'], 'adapters': global_state['adapters'],
        'local_head': local_state['model'], 'labels': labels, 'lambda': seal['local']['weight'],
        'lora': LORA, 'size': [672, 294], 'crop_size': 336, 'native_weights': global_state['spec']['native_weights'],
        'manifest_sha256': summary['manifest_sha256'], 'seed': c['seed'], 'consistency_arm': arm})
    atomic_json(output / 'complete.json', {'metrics': metrics, 'selection': seal,
        'inference_sha256': file_sha256(output / 'inference.pt'), 'pilot_single_seed': True})


def probe(c):
    import torch
    from .foundation_cache import RawImages
    from .foundation_train import classifier_loss
    from .streetclip_adapt import encode_train
    from .image_consistency import perturb, symmetric_kl
    labels, rows, support, summary, warm, native = setup(c)
    records = sorted((r for r in rows if r['split'] == 'train'),
                     key=lambda r: (int(r['width']) * int(r['height']), r['relative_path']))
    selected = [records[i * (len(records) - 33) // 31] for i in range(32)] + records[-32:]
    images = RawImages(c['data_root'], selected)
    counts = torch.tensor([int(s['train']) for s in support], device='cuda')
    measurements = {}
    for arm in c['arms']:
        model, processor, head = initial_model(c, labels, warm, native, torch.device('cuda'))
        torch.cuda.synchronize()
        began = time.monotonic()
        last_agreement = None
        for start in range(0, len(selected), 8):
            batch = [images[i][0] for i in range(start, start + 8)]
            target = torch.tensor([int(r['label_id']) for r in selected[start:start + 8]], device='cuda')
            logits = head(encode_train(batch, model, processor, torch.device('cuda'), (672, 294)))
            loss = classifier_loss(logits, target, 'logit_adjusted', counts, .5)
            if arm == 'consistency':
                other_images = [perturb(im, r['relative_path'], c['seed'], 1, c['consistency'])
                                for im, r in zip(batch, selected[start:start + 8])]
                other = head(encode_train(other_images, model, processor, torch.device('cuda'), (672, 294)))
                agreement = symmetric_kl(logits, other, c['consistency']['temperature'])
                last_agreement = float(agreement.detach())
                loss = loss + c['consistency']['weight'] * agreement
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise ValueError('Allocated GPU gradient preflight failed')
            model.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        measurements[arm] = {'samples': len(selected), 'seconds': time.monotonic() - began,
                             'last_batch_consistency_kl': last_agreement, 'no_optimizer_steps': True}
        del model, processor, head, loss, logits, gradients
        if arm == 'consistency':
            del other, agreement
        torch.cuda.empty_cache()
    result = {'train_only': True, 'arms': measurements, 'gpu': torch.cuda.get_device_name(0),
              'conservative_total_seconds': forecast_seconds([measurements[k]['seconds'] for k in c['arms']],
                                                            64, c['original_six_epoch_seconds'])}
    atomic_json(Path(c['output']) / 'gpu_timing_admission.json', result)
    print(json.dumps(result), flush=True)


def run(c):
    from .lt_soups_recovery import sharing_guard
    from .paper_campaign import execute
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit() or os.environ.get('SLURM_JOB_NAME') != 'phuc_consistency':
        raise RuntimeError('Run only in this single approved allocation')
    sharing_guard(Path(c['root']), job)
    output = Path(c['output'])
    status = {'job_id': job, 'seed': c['seed'], 'pilot_single_seed': True, 'state': 'running',
              'distillation': False, 'automatic_next_job': False, 'requeue': False}
    began = time.monotonic()
    prefix = [c['python'], '-m', 'geofusion.consistency_pipeline', '--config', c['source'] + '/consistency.json']
    steps = [('probe', None), ('fit', 'baseline'), ('fit', 'consistency'), ('test', 'baseline'), ('test', 'consistency')]
    for stage, arm in steps:
        remaining = 18 * 3600 - (time.monotonic() - began)
        if stage == 'fit' and arm == 'baseline':
            timing = json.loads((output / 'gpu_timing_admission.json').read_text())
            if timing['conservative_total_seconds'] > remaining - 300:
                status.update(state='stopped_runtime_forecast', timing=timing)
                atomic_json(output / 'status.json', status)
                return
        if remaining < 300:
            raise RuntimeError('Stop at the single-allocation time budget; no automatic retry')
        status.update(stage=stage, arm=arm)
        atomic_json(output / 'status.json', status)
        command = [*prefix, '--stage', stage]
        if arm:
            command += ['--arm', arm]
        rc = execute(command, c['source'], output / (stage + '_' + str(arm) + '.log'),
                     min(remaining - 120, 900) if stage == 'probe' else remaining - 120)
        if rc:
            status.update(state='failed_or_timed_out', returncode=rc)
            atomic_json(output / 'status.json', status)
            raise SystemExit(1)
    from geobaseline.io import load_json, file_sha256
    from .streetclip_lora_rerank import five_deltas
    baseline = load_json(output / 'baseline/test/metrics.json')
    consistency = load_json(output / 'consistency/test/metrics.json')
    original = load_json(Path(c['baseline']) / 'test/metrics.json')
    assert baseline['samples'] == consistency['samples'] == original['samples'] == 7504
    assert all(m['manifest_sha256'] == c['manifest_sha256'] for m in (baseline, consistency, original))
    protected = load_json(output / 'protected_baseline_sha256.json')
    if any(file_sha256(Path(c['baseline']) / name) != sha for name, sha in protected.items()):
        raise ValueError('Published baseline inputs changed')
    comparison = {'seed': c['seed'], 'pilot_single_seed': True, 'published_baseline_same_seed': original,
                  'matched_retrained_baseline': baseline, 'consistency': consistency,
                  'delta_consistency_vs_matched_baseline_pp': five_deltas(baseline, consistency),
                  'delta_matched_baseline_vs_published_same_seed_pp': five_deltas(original, baseline),
                  'all_training_and_selection_sealed_before_new_test': True,
                  'test_used_for_hyperparameter_selection': False, 'distillation': False}
    comparison['published_baseline_inputs_unchanged'] = True
    atomic_json(output / 'comparison.json', comparison)
    status.update(state='complete', elapsed_seconds=time.monotonic() - began)
    atomic_json(output / 'status.json', status)
    atomic_json(output / 'complete.json', status)
    print(json.dumps(comparison), flush=True)


def main():
    import torch
    from geobaseline.io import load_json
    # Use fsync-protected checkpoint writes for every imported training stage.
    from . import osv_adapt, streetclip_lora_rerank
    from .lt_soups_math import atomic_checkpoint
    osv_adapt.save_checkpoint = atomic_checkpoint
    streetclip_lora_rerank.save_checkpoint = atomic_checkpoint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--stage', choices=('run', 'probe', 'fit', 'test'), default='run')
    p.add_argument('--arm', choices=('baseline', 'consistency'))
    a = p.parse_args()
    c = load_json(a.config)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Use one allocated MIG GPU')
    if a.stage == 'run':
        run(c)
    elif a.stage == 'probe':
        probe(c)
    elif a.stage == 'fit':
        prepare_arm(c, a.arm)
    else:
        test_arm(c, a.arm)


if __name__ == '__main__':
    main()
