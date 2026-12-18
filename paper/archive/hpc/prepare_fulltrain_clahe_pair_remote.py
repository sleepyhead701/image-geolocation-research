"""Prepare and submit exactly the user-authorized CLAHE then uniform+CLAHE jobs."""
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path

from hpc.prepare_fulltrain_dense_pair_remote import ROOT, project_queue, run, save, sha

MODES = ('clahe', 'uniform_clahe')


def batch_text(source, mode):
    py = ROOT/'envs/foundation_v3/bin/python'; pair = source/'pair_manifest.json'
    lines = ['#!/bin/bash', '#SBATCH --account=uit', '#SBATCH --partition=normal', '#SBATCH --qos=mig2-35',
        '#SBATCH --ntasks=1', '#SBATCH --cpus-per-task=4', '#SBATCH --mem=16G',
        '#SBATCH --gres=gpu:2g.35gb:1', '#SBATCH --time=20:00:00', '#SBATCH --no-requeue',
        'set -eo pipefail', f'source {ROOT}/projects/geoguessr/hpc/environment.sh', 'set -u', f'cd {source}',
        f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
        'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
        'export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
        f'exec 9>{source}/pair_gpu.lock', 'flock -n 9',
        f'{py} -u -m geofusion.fulltrain_clahe_schedule --pair {pair} --mode {mode} --action check-start',
        f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.fulltrain_clahe_study --config {source}/study.json --mode {mode}']
    if mode == 'clahe':
        lines.append(f'{py} -u -m geofusion.fulltrain_clahe_schedule --pair {pair} --action release-second')
    return '\n'.join(lines)+'\n'


def check_queue(allowed=()):
    own = project_queue()
    for j in own:
        if j['job_id'] == '308698' and j['fields'].get('Reason') == 'JobHeldUser': continue
        if j['job_id'] in allowed: continue
        raise ValueError('Unexpected own project job; inspect before submitting')
    return own


def prepare(source):
    os.chdir(source)
    if (source/'prepared.json').exists(): return json.loads((source/'prepared.json').read_text())
    config = json.loads((source/'deployment_request.json').read_text())
    own = check_queue()
    output = Path(config['output_root'])
    if not output.resolve().is_relative_to(ROOT/'runs') or output.exists():
        raise ValueError('Use a new isolated output directory')
    output.mkdir(parents=True)
    probe = output/'capacity_probe.bin'; size = 64*1024**2; block = b'C'*1024**2
    try:
        with probe.open('wb') as stream:
            for _ in range(size//len(block)): stream.write(block)
            stream.flush(); os.fsync(stream.fileno())
        if probe.stat().st_size != size: raise OSError('Persistent quota probe was incomplete')
    finally: probe.unlink(missing_ok=True)
    from geofusion.cache import canonical_hash
    snapshot = {p.relative_to(source).as_posix(): sha(p) for folder in ['geofusion', 'geobaseline']
                for p in (source/folder).glob('*.py')}
    config['source_snapshot_sha256'] = canonical_hash(snapshot)
    save(source/'study.json', config)
    for mode in MODES:
        script = source/f'run_{mode}.sbatch'; script.write_text(batch_text(source, mode))
        run(['bash', '-n', str(script)], timeout=20)
    controls = {str(p.relative_to(source)): sha(p) for p in
        [source/'study.json', source/'hpc/prepare_fulltrain_clahe_pair_remote.py',
         source/'hpc/prepare_fulltrain_dense_pair_remote.py', *[source/f'run_{m}.sbatch' for m in MODES]]}
    save(source/'snapshot_sha256.json', dict(snapshot, **controls))
    py = str(ROOT/'envs/foundation_v3/bin/python')
    env = dict(os.environ, PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),
        CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    tests = run([py, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests/test_fulltrain_clahe.py',
                 'tests/test_fulltrain_dense.py', 'tests/test_fulltrain_dense_schedule.py',
                 'tests/test_streetclip_clahe_recovery.py', 'tests/test_streetclip_crop_experiments.py'],
                cwd=source, env=env, timeout=240)
    (source/'cpu_tests.txt').write_text(tests)
    verified = run([py, '-m', 'geofusion.fulltrain_clahe_study', '--config', str(source/'study.json'),
                    '--mode', 'clahe', '--verify-only'], cwd=source, env=env, timeout=240)
    (source/'verified_inputs.json').write_text(verified)
    shape = run([py, '-c', "from pathlib import Path; import json,torch; "
        "from geofusion.fulltrain_dense_study import load_heads; "
        "from geofusion.fulltrain_clahe_study import load_uniform; "
        "from geofusion.geobench_train import verify_split; "
        "c=json.loads(Path('study.json').read_text()); labels,rows,_,_=verify_split(Path(c['prepared'])); "
        "states=[load_heads(Path(c['base_run']),s,labels,torch.device('cpu')) for s in (406,407,408)]; "
        "uniform=[load_uniform(c,s,torch.device('cpu')) for s in (406,407,408)]; "
        "assert all(h.linear.weight.shape==(124,768) and l.linear.weight.shape==(124,768) for h,l,_ in states); "
        "assert all(h.linear.weight.shape==(124,768) and not any(p.requires_grad for p in h.parameters()) for h,_ in uniform); "
        "print(json.dumps({'base_bundles_loaded':3,'uniform_heads_loaded':3,'head_shape':[124,768],'cpu_only':True}))"],
        cwd=source, env=env, timeout=120)
    receipt = {'source': str(source), 'output_root': str(output), 'capacity_write_fsync_bytes': size,
        'cpu_tests': tests.strip(), 'verified_inputs': True, 'checkpoint_shape_probe': shape.strip(),
        'source_snapshot_sha256': config['source_snapshot_sha256'], 'queue_before': own,
        'seeds': [406,407,408], 'modes': list(MODES), 'gpu_per_job': 'MIG 2g.35gb x1',
        'walltime_hours_each': 20, 'execution_budget_hours_each': 18, 'minimum_break_hours': 4,
        'baseline_retraining': False, 'uniform_retraining': False,
        'runtime_estimate_hours': {'clahe': [1,5], 'uniform_clahe': [.3,2]},
        'runtime_evidence': 'Previous 3-seed CLAHE recovery: 3h09m; frozen full-train uniform job 369705: 1h17m. Stage 2 extracts only validation/test uniform features and reuses both heads.',
        'persistent_outputs': 'Heads, predictions, metrics, CLAHE validation/test class scores and feature hash manifests; image feature caches are node-local temporary float32.',
        'prepared_at_server_local': datetime.now().isoformat()}
    save(source/'prepared.json', receipt)
    return receipt


def submit(source):
    prepared = prepare(source); config = json.loads((source/'study.json').read_text())
    record = source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record.exists(): return json.loads(record.read_text())
        manifest = source/'pair_manifest.json'
        pair = json.loads(manifest.read_text()) if manifest.exists() else {
            'source': str(source), 'output_root': config['output_root'], 'minimum_break_seconds': 14400,
            'previous_job_id': config['previous_job_id'], 'authorization': config['authorization'],
            'jobs': {}, 'automatic_additional_jobs': False}
        check_queue([j['job_id'] for j in pair['jobs'].values()])
        snapshot = json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/p) != wanted for p,wanted in snapshot.items()):
            raise ValueError('Prepared source or controls changed')
        for mode, name in [('clahe', 'phuc_ft_clahe'), ('uniform_clahe', 'phuc_ft_uni_clahe')]:
            if mode in pair['jobs']: continue
            batch = source/f'run_{mode}.sbatch'; comment = config['pair_id']+'_'+mode
            command = ['sbatch', '--parsable', '--hold', '--no-requeue', '--nice=1000',
                '--job-name='+name, '--chdir='+str(source), '--comment='+comment,
                '--output='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.out')),
                '--error='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.err'))]
            if mode == 'uniform_clahe': command.append('--dependency=afterok:'+pair['jobs']['clahe']['job_id'])
            command.append(str(batch))
            run([command[0], '--test-only', *command[1:]], timeout=45)
            result = run(command, timeout=45).strip().split(';')[0]
            if not result.isdigit(): raise ValueError('No actual Slurm job ID returned')
            pair['jobs'][mode] = {'job_id': result, 'batch': str(batch), 'comment': comment}
            save(manifest, pair)
        # Keep the cooldown after the previous pair even if submission occurs early.
        text = run(['sacct','-X','-n','-P','-j',config['previous_job_id'],'-S','2026-12-01',
                    '--format=JobIDRaw,State,End'], timeout=30)
        previous = [x.split('|') for x in text.splitlines() if x.split('|')[0] == config['previous_job_id']]
        if len(previous) != 1 or previous[0][1] != 'COMPLETED': raise ValueError('Previous job is incomplete')
        earliest = datetime.fromisoformat(previous[0][2])+timedelta(hours=4,minutes=5)
        first = pair['jobs']['clahe']['job_id']
        if earliest > datetime.now(): run(['scontrol','update','JobId='+first,'StartTime='+earliest.isoformat()],timeout=30)
        run(['scontrol', 'release', first], timeout=30)
        after = check_queue([j['job_id'] for j in pair['jobs'].values()])
        expected = {j['job_id'] for j in pair['jobs'].values()}
        if not expected.issubset({j['job_id'] for j in after}): raise ValueError('Both submitted jobs were not observed')
        receipt = {'pair_id': config['pair_id'], **pair, 'prepared': prepared, 'queue_after': after,
            'submitted_at_server_local': datetime.now().isoformat(), 'second_job_initially_held': True,
            'second_release': 'After successful CLAHE job: afterok dependency, delayed eligibility by 4h05m; startup independently checks >=4h after the actual EndTime.',
            'requeue': False, 'old_random_job_308698_untouched': True}
        save(record, receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--submit', action='store_true')
    args = parser.parse_args(); source = Path(__file__).resolve().parents[1]
    if not source.resolve().is_relative_to(ROOT/'projects'): raise ValueError('Wrong deployment root')
    print(json.dumps(submit(source) if args.submit else prepare(source)), flush=True)


if __name__ == '__main__': main()
