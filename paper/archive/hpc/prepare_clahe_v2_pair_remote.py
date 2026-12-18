"""Prepare and submit the explicitly requested trained-head CLAHE retry pair."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path

from hpc.prepare_fulltrain_dense_pair_remote import ROOT,project_queue,run,save,sha

MODES=('clahe','uniform_clahe')
EXISTING={'308698','381644','381646','381648'}


def own_queue(allowed=()):
    jobs=project_queue()
    if any(j['job_id'] not in EXISTING|set(allowed) for j in jobs):
        raise ValueError('Unexpected own project work appeared; inspect before retrying')
    if any(j['fields'].get('JobState') in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED') and j['job_id'] not in allowed for j in jobs):
        raise ValueError('Another project allocation is active; do not overlap')
    return jobs


def batch_text(source,mode):
    py=ROOT/'envs/foundation_v3/bin/python'
    return '\n'.join(['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal','#SBATCH --qos=mig2-35',
        '#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --mem=16G','#SBATCH --gres=gpu:2g.35gb:1',
        '#SBATCH --time=20:00:00','#SBATCH --no-requeue','set -eo pipefail',
        f'source {ROOT}/projects/geoguessr/hpc/environment.sh','set -u',f'cd {source}',
        f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
        'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
        'export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
        f'exec 9>{source}/pair_gpu.lock','flock -n 9',
        f'{py} -u -m geofusion.clahe_v2_schedule --pair {source}/pair_manifest.json --mode {mode}',
        f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.fulltrain_clahe_v2 --config {source}/study.json --mode {mode}'])+'\n'


def prepare(source):
    os.chdir(source)
    if (source/'prepared.json').exists():return json.loads((source/'prepared.json').read_text())
    config=json.loads((source/'deployment_request.json').read_text())
    if not config.get('user_waived_four_hour_break') or config.get('minimum_break_seconds')!=0:
        raise ValueError('Require the explicit latest user override')
    own=own_queue();out=Path(config['output_root'])
    if not out.resolve().is_relative_to(ROOT/'runs') or out.exists():raise ValueError('Use a new isolated retry output')
    out.mkdir(parents=True)
    probe=out/'capacity_probe.bin';size=128*1024**2;block=b'V'*1024**2
    try:
        with probe.open('wb') as stream:
            for _ in range(size//len(block)):stream.write(block)
            stream.flush();os.fsync(stream.fileno())
        if probe.stat().st_size!=size:raise OSError('Persistent quota probe incomplete')
    finally:probe.unlink(missing_ok=True)
    from geofusion.cache import canonical_hash
    snapshot={str(p.relative_to(source)):sha(p) for folder in ['geofusion','geobaseline'] for p in (source/folder).glob('*.py')}
    config['source_snapshot_sha256']=canonical_hash(snapshot);save(source/'study.json',config)
    for mode in MODES:
        p=source/f'run_{mode}.sbatch';p.write_text(batch_text(source,mode));run(['bash','-n',str(p)],timeout=20)
    for p in [source/'study.json',source/'hpc/prepare_clahe_v2_pair_remote.py',source/'hpc/prepare_fulltrain_dense_pair_remote.py',*[source/f'run_{m}.sbatch' for m in MODES]]:
        snapshot[str(p.relative_to(source))]=sha(p)
    save(source/'snapshot_sha256.json',snapshot)
    old=Path(config['old_clahe_run'])
    protected={str(p.relative_to(old)):sha(p) for p in old.rglob('*') if p.is_file()}
    save(source/'protected_v1_outputs.json',protected)
    py=str(ROOT/'envs/foundation_v3/bin/python')
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',
        PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_trained_clahe_head.py','tests/test_fulltrain_clahe_v2.py',
        'tests/test_clahe_v2_schedule.py','tests/test_candidate_study.py','tests/test_fulltrain_clahe.py',
        'tests/test_fulltrain_dense.py','tests/test_fulltrain_dense_schedule.py','tests/test_streetclip_clahe_recovery.py',
        'tests/test_streetclip_crop_experiments.py'],cwd=source,env=env,timeout=300)
    (source/'cpu_tests.txt').write_text(tests)
    verified=run([py,'-m','geofusion.fulltrain_clahe_v2','--config',str(source/'study.json'),'--mode','clahe','--verify-only'],
        cwd=source,env=env,timeout=240)
    (source/'verified_inputs.json').write_text(verified)
    actual=run([py,'-c',r'''
from pathlib import Path
import json
from geofusion.trained_clahe_head import verify_trained_checkpoint
c=json.loads(Path('study.json').read_text());rejected=[]
for seed in [406,407,408]:
 try:verify_trained_checkpoint(Path(c['old_clahe_run'])/f'clahe/seed_{seed}/auxiliary')
 except ValueError as e:
  assert 'epoch zero' in str(e);rejected.append(seed)
assert rejected==[406,407,408]
print(json.dumps({'actual_old_epoch0_components_rejected':rejected,'cpu_only':True}))
'''],cwd=source,env=env,timeout=90)
    if protected!={str(p.relative_to(old)):sha(p) for p in old.rglob('*') if p.is_file()}:
        raise ValueError('An old CLAHE result changed during preparation')
    receipt={'source':str(source),'output_root':str(out),'cpu_tests':tests.strip(),'verified_inputs':True,
        'capacity_write_fsync_bytes':size,'actual_old_bug_regression':actual.strip(),
        'source_snapshot_sha256':config['source_snapshot_sha256'],'queue_before':own,'seeds':[406,407,408],
        'modes':list(MODES),'minimum_break_seconds':0,'user_waived_four_hour_break':True,
        'gpu_per_job':'MIG 2g.35gb x1; sequential only','walltime_hours_each':20,'execution_budget_hours_each':18,
        'encoder_retraining':False,'uniform_retraining':False,'epochs':60,
        'selection':'Trained-only best head (epochs>=1) selected by positive-weight validation; lambda0 remains a separate deployment fallback. Fusion reuses only trained components.',
        'old_results_unchanged':True,'old_clahe_files_protected':len(protected),
        'runtime_estimate_hours':{'clahe':[4,6],'uniform_clahe':[.3,1]},
        'runtime_evidence':'Original full 3-seed CLAHE job 379555 took 4h54m; combination 379557 took 24m38s. Encoder, feature recipe and head training schedule unchanged.',
        'prepared_at_server_local':datetime.now().isoformat()}
    save(source/'prepared.json',receipt);return receipt


def submit(source):
    prepared=prepare(source);config=json.loads((source/'study.json').read_text());record=source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():return json.loads(record.read_text())
        manifest=source/'pair_manifest.json'
        pair=json.loads(manifest.read_text()) if manifest.exists() else {
            'source':str(source),'output_root':config['output_root'],'minimum_break_seconds':0,
            'user_waived_four_hour_break':True,'authorization':config['authorization'],'jobs':{},'automatic_additional_jobs':False}
        own_queue([j['job_id'] for j in pair['jobs'].values()])
        snapshot=json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/p)!=wanted for p,wanted in snapshot.items()):raise ValueError('Prepared retry source changed')
        for mode,name in [('clahe','phuc_clahe_v2'),('uniform_clahe','phuc_uni_clahe_v2')]:
            if mode in pair['jobs']:continue
            batch=source/f'run_{mode}.sbatch';comment=config['pair_id']+'_'+mode
            command=['sbatch','--parsable','--hold','--no-requeue','--nice=1000','--job-name='+name,
                '--chdir='+str(source),'--comment='+comment,
                '--output='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.out')),
                '--error='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.err'))]
            if mode=='uniform_clahe':command.append('--dependency=afterok:'+pair['jobs']['clahe']['job_id'])
            command.append(str(batch));run([command[0],'--test-only',*command[1:]],timeout=45)
            job=run(command,timeout=45).strip().split(';')[0]
            if not job.isdigit():raise ValueError('No actual Slurm job ID returned')
            pair['jobs'][mode]={'job_id':job,'batch':str(batch),'comment':comment};save(manifest,pair)
        from geofusion.clahe_v2_schedule import gate_candidates
        gate=gate_candidates(pair,config['candidate_manifest'])
        # afterok enforces ordering; no BeginTime and no post-run four-hour delay.
        run(['scontrol','release',pair['jobs']['uniform_clahe']['job_id']],timeout=30)
        run(['scontrol','release',pair['jobs']['clahe']['job_id']],timeout=30)
        after=own_queue([j['job_id'] for j in pair['jobs'].values()])
        expected={j['job_id'] for j in pair['jobs'].values()}
        if not expected.issubset({j['job_id'] for j in after}):raise ValueError('Could not observe both retry jobs')
        receipt={'pair_id':config['pair_id'],**pair,'prepared':prepared,'candidate_schedule_gate':gate,
            'queue_after':after,'submitted_at_server_local':datetime.now().isoformat(),
            'both_jobs_released':True,'second_dependency':'afterok:'+pair['jobs']['clahe']['job_id'],
            'no_four_hour_break':True,'old_random_308698_untouched':True,'old_results_unchanged':True}
        save(record,receipt);return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submit',action='store_true');a=p.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not source.resolve().is_relative_to(ROOT/'projects'):raise ValueError('Wrong retry source root')
    print(json.dumps(submit(source) if a.submit else prepare(source)),flush=True)


if __name__=='__main__':main()
