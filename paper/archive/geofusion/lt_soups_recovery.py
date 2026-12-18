"""Resume the failed full-train control with its original scientific provenance."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from .durable_json import atomic_json


def reset_torn_cache(directory, expected_spec):
    """Retain the arrays, but recompute all rows when commit metadata was lost."""
    directory = Path(directory)
    if json.loads((directory / 'spec.json').read_text()) != expected_spec:
        raise ValueError('Cache is bound to another model or dataset')
    names = ('progress.json', 'paths.json', 'complete.json')
    if any(not (directory / name).exists() or (directory / name).stat().st_size != 0 for name in names):
        raise ValueError('Recovery is restricted to the three confirmed empty commit files')
    backup = directory / 'empty_metadata_before_recovery'
    backup.mkdir(exist_ok=False)
    for name in names:
        (directory / name).replace(backup / name)
    from .cache import canonical_hash
    atomic_json(directory / 'progress.json', {'completed': 0, 'fingerprint': canonical_hash(expected_spec)})
    return {'recompute_all_rows': True, 'arrays_retained': True,
            'empty_metadata_backup': str(backup), 'spec': expected_spec}


def sharing_guard(root, job):
    import re
    active = subprocess.check_output(['squeue', '-r', '-u', 'binhvp', '-h', '-t', 'R,CG,CF,S', '-o', '%i'], text=True)
    for other in active.split():
        if other == job:
            continue
        text = subprocess.check_output(['scontrol', 'show', 'job', '-o', other], text=True)
        match = re.search(r'\bCommand=([^ ]+)', text)
        if match and match.group(1).startswith(str(root / 'projects') + '/'):
            raise RuntimeError('Another project job is active; stop without retry: ' + other)
    now = datetime.now()
    history = subprocess.check_output(['sacct', '-X', '-n', '-P', '-u', 'binhvp', '-S',
        (now - timedelta(hours=4)).replace(microsecond=0).isoformat(),
        '--format=JobIDRaw,JobName%128,End,State,WorkDir%256'], text=True)
    for line in history.splitlines():
        row = line.split('|')
        if len(row) < 5:
            continue
        other, name, ended, state, workdir = row[:5]
        if other == job or ended in ('Unknown', 'None', '') or not name.startswith('phuc_'):
            continue
        if workdir != str(root) and not workdir.startswith(str(root) + '/'):
            continue
        end = datetime.fromisoformat(ended)
        if end <= now < end + timedelta(hours=4):
            raise RuntimeError('A project job finished less than four hours ago; stop without retry')


def finish_from_saved_merge(args, seed, prepared, config, native, plan, device):
    """Use the saved merge; do not retrain or rewrite the completed member."""
    import torch
    from geobaseline.io import load_json, file_sha256
    from . import lt_soups_suite as base
    from .cache import canonical_hash
    from .foundation_train import CountryHead
    from .lt_soups_math import apply_deltas, atomic_checkpoint
    from .lt_soups_train import cpu_state, fit_classifier
    from .streetclip_lora_rerank import build_cache, split_cache, fit_reranker
    labels, rows, support, summary = prepared
    directory = args.output / f'seed_{seed}'
    merged = torch.load(directory / 'merged.pt', map_location='cpu', weights_only=True)
    merge_sha = file_sha256(directory / 'merged.pt')
    spec = {'seed': seed, 'version': base.VERSION, 'merged_sha256': merge_sha,
            'manifest_sha256': plan['manifest_sha256'], 'source_sha256': plan['source_sha256'],
            'native_weights': plan['native_weights']}
    cache = directory / 'features'
    model, processor = base.new_encoder(args, native, device)
    apply_deltas(model, merged['deltas'])
    meta = build_cache(cache, rows, args.root / 'data/compressed_dataset', model, processor, device, spec)
    del model, processor
    torch.cuda.empty_cache()
    gx, crops, y, _ = split_cache(cache, rows, device, 'train')
    vx, vcrops, vy, _ = split_cache(cache, rows, device, 'val')
    crt = fit_classifier(directory / 'classifier', seed, (gx, y), (vx, vy), labels, support,
        config['classifier'], {'merged_sha256': merge_sha, 'features_sha256': meta['sha256'],
                               'plan_sha256': canonical_hash(plan)}, merged['head'])
    head = CountryHead(gx.shape[1], len(labels)).to(device)
    head.load_state_dict(torch.load(directory / 'classifier/best.pt', map_location='cpu', weights_only=True)['head'])
    with torch.no_grad():
        scores, vscores = head(gx), head(vx)
    local = fit_reranker(directory / 'local', seed, (crops, y, scores), (vcrops, vy, vscores), labels, support,
        device, {'merged_sha256': merge_sha, 'classifier_sha256': crt['checkpoint_sha256'],
                 'cache_fingerprint': meta['fingerprint'], 'plan_sha256': canonical_hash(plan)}, config=config['reranker'])
    seal = {'seed': seed, 'merged_sha256': merge_sha, 'merge': merged['selected'], 'classifier': crt,
            'local': local, 'test_used_for_selection': False, 'plan_sha256': canonical_hash(plan)}
    atomic_json(directory / 'selection_sealed_before_test.json', seal)
    atomic_checkpoint(directory / 'inference.pt', {'version': base.VERSION, 'seed': seed, 'deltas': merged['deltas'],
        'head': cpu_state(head), 'local_head': torch.load(directory / 'local/best.pt', map_location='cpu', weights_only=True)['model'],
        'lambda': local['weight'], 'labels': labels, 'size': [672, 294], 'crop_size': 336, 'scale': 25.,
        'native_weights': plan['native_weights'], 'manifest_sha256': plan['manifest_sha256'],
        'selection_sha256': file_sha256(directory / 'selection_sealed_before_test.json')})
    atomic_json(directory / 'training_complete.json', {'seed': seed, 'plan_sha256': canonical_hash(plan),
        'selection': seal, 'inference_sha256': file_sha256(directory / 'inference.pt'), 'test_evaluated': False})


def main():
    import torch
    from geobaseline.io import load_json, file_sha256
    from . import lt_soups_ablations as task, lt_soups_suite as base
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    a = p.parse_args()
    c = load_json(a.config)
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit() or os.environ.get('SLURM_JOB_NAME') != 'phuc_lt_recover':
        raise RuntimeError('Use the approved one-off allocation')
    args = SimpleNamespace(**{k: Path(v) if k != 'kind' else v for k, v in c['arguments'].items()})
    sharing_guard(args.root, job)
    if not torch.cuda.is_available():
        raise RuntimeError('An allocated MIG GPU is required')
    torch.set_num_threads(2)
    device = torch.device('cuda')
    config, prepared, native, subsets, plan = task.initialize(args)
    if plan != load_json(args.output / 'experiment.json'):
        raise ValueError('Original experiment provenance changed')
    for seed in config['seeds']:
        if seed == 407 and not (args.output / 'seed_407/training_complete.json').exists():
            task.verify_identity(args.output / 'seed_407', config)
            finish_from_saved_merge(args, seed, prepared, config, native, plan, device)
        else:
            base.train_seed(args, seed, prepared, config, native, subsets, plan, device)
        task.verify_identity(args.output / f'seed_{seed}', config)
        torch.cuda.empty_cache()
    task.finish(args, prepared, config, plan, device)
    atomic_json(args.output / 'recovery_complete.json', {'job_id': job, 'original_failed_job': '308696',
        'scientific_plan_unchanged': True, 'ablation_complete_sha256': file_sha256(args.output / 'ablation_complete.json')})


if __name__ == '__main__':
    main()
