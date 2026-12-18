"""Prepare/submit the single explicitly authorized uniform-then-XAI pair."""
import argparse
from datetime import datetime,timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path('/datastore/binhvp/DinhThienPhuc')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    from geofusion.durable_json import atomic_json
    atomic_json(path,value)


def run(command,**kwargs):
    result=subprocess.run(command,capture_output=True,text=True,**kwargs)
    if result.returncode:raise RuntimeError('Command failed: '+str(command)+'\n'+result.stdout+'\n'+result.stderr)
    return result.stdout+result.stderr


def project_queue():
    result=[]
    for jid in run(['squeue','-r','-u','binhvp','-h','-o','%i'],timeout=30).split():
        text=run(['scontrol','show','job','-o',jid],timeout=30)
        if any(p in text for p in [str(ROOT),'/datastore/binhvp/phucdt']):
            result.append({'job_id':jid,'description':text.strip(),
                           'fields':dict(re.findall(r'(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)',text))})
    return result


def batch_text(source,mode):
    py=ROOT/'envs/foundation_v3/bin/python';pair=source/'pair_manifest.json'
    lines=['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal','#SBATCH --qos=mig2-35',
           '#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --mem=16G',
           '#SBATCH --gres=gpu:2g.35gb:1','#SBATCH --time=20:00:00','#SBATCH --no-requeue',
           'set -eo pipefail',f'source {ROOT}/projects/geoguessr/hpc/environment.sh','set -u',
           f'cd {source}',f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
           'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
           'export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
           f'exec 9>{source}/pair_gpu.lock','flock -n 9',
           f'{py} -u -m geofusion.fulltrain_dense_schedule --pair {pair} --mode {mode} --action check-start',
           f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.fulltrain_dense_study --config {source}/study.json --mode {mode}']
    if mode=='uniform_dense':
        lines.append(f'{py} -u -m geofusion.fulltrain_dense_schedule --pair {pair} --action release-second')
    return '\n'.join(lines)+'\n'


def prepare(source):
    os.chdir(source)
    config=json.loads((source/'deployment_request.json').read_text())
    if (source/'prepared.json').exists():return json.loads((source/'prepared.json').read_text())
    own=project_queue()
    if any(j['job_id']!='308698' or j['fields'].get('Reason')!='JobHeldUser' for j in own):
        raise ValueError('Inspect unexpected own project jobs before preparing this pair')
    output=Path(config['output_root'])
    if not output.resolve().is_relative_to(ROOT) or output.exists():raise ValueError('Use a new isolated output')
    output.mkdir(parents=True)
    # Actual writes/fsync catch shared-account quota exhaustion before submission.
    probe=output/'capacity_probe.bin';block=b'F'*1024*1024;size=32*1024**2
    try:
        with probe.open('wb') as stream:
            for _ in range(size//len(block)):stream.write(block)
            stream.flush();os.fsync(stream.fileno())
        if probe.stat().st_size!=size:raise OSError('Capacity probe did not persist completely')
    finally:probe.unlink(missing_ok=True)
    snapshot={p.relative_to(source).as_posix():sha(p) for folder in ['geofusion','geobaseline']
              for p in (source/folder).glob('*.py')}
    from geofusion.cache import canonical_hash
    config['source_snapshot_sha256']=canonical_hash(snapshot)
    save(source/'study.json',config)
    save(source/'snapshot_sha256.json',snapshot)
    for mode in ['uniform_dense','xai_dense']:
        batch=source/f'run_{mode}.sbatch';batch.write_text(batch_text(source,mode))
        run(['bash','-n',str(batch)],timeout=20)
    py=str(ROOT/'envs/foundation_v3/bin/python')
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),
             PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_fulltrain_dense.py',
               'tests/test_fulltrain_dense_schedule.py','tests/test_streetclip_xai_regions.py'],cwd=source,env=env,timeout=180)
    (source/'cpu_tests.txt').write_text(tests)
    checked=run([py,'-m','geofusion.fulltrain_dense_study','--config',str(source/'study.json'),
                 '--mode','uniform_dense','--verify-only'],cwd=source,env=env,timeout=240)
    (source/'verified_inputs.json').write_text(checked)
    # Load each actual compact bundle on CPU to check the heads/delta schemas.
    shape_probe=r'''
from pathlib import Path
import json,torch
from geofusion.foundation_train import CountryHead
from geofusion.geobench_train import verify_split
from geofusion.fulltrain_dense_study import load_heads
c=json.loads(Path('study.json').read_text());labels,rows,_,_=verify_split(Path(c['prepared']))
for seed in (406,407,408):
 h,l,s=load_heads(Path(c['base_run']),seed,labels,torch.device('cpu'))
 assert h.linear.weight.shape==(124,768) and l.linear.weight.shape==(124,768)
 assert s['seed']==seed and len(s['deltas'])==4 and all(torch.isfinite(v).all() for v in s['deltas'].values())
print(json.dumps({'actual_bundles_loaded':3,'head_shape':[124,768],'merged_delta_tensors_per_seed':4,'cpu_only':True}))
'''
    shape=run([py,'-c',shape_probe],cwd=source,env=env,timeout=90)
    receipt={'source':str(source),'output_root':str(output),'capacity_write_fsync_bytes':size,
             'source_snapshot_sha256':config['source_snapshot_sha256'],'cpu_tests':tests.strip(),
             'actual_checkpoint_shape_probe':shape.strip(),'verified_inputs':True,'queue_before':own,
             'modes':['uniform_dense','xai_dense'],'seeds':[406,407,408],'gpu_per_job':'MIG 2g.35gb x1',
             'walltime_hours':20,'execution_budget_hours':18,'minimum_break_hours':4,
             'baseline_retraining':False,'baseline_macro_f1':.6528757056427338,
             'cache_storage':'Node-local temporary directory, original float32. Datastore retains heads, predictions, metrics and feature hash manifests only.',
             'runtime_estimate_hours':{'uniform_dense':[1,4],'xai_dense':[2,8]},
             'runtime_evidence':'Earlier job 65755 completed all three seeds and eight auxiliary branches plus dense/XAI and crop extraction in 6:54:22. New jobs extract one dense readout and train one auxiliary head per seed, without encoder training.',
             'prepared_at_server_local':datetime.now().isoformat()}
    save(source/'prepared.json',receipt)
    return receipt


def submit(source):
    prepared=prepare(source);config=json.loads((source/'study.json').read_text())
    receipt_path=source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt_path.exists():return json.loads(receipt_path.read_text())
        own=project_queue()
        if any(j['job_id']!='308698' or j['fields'].get('Reason')!='JobHeldUser' for j in own):
            raise ValueError('Unexpected own project work appeared; no jobs submitted')
        snapshot=json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/p)!=v for p,v in snapshot.items()):raise ValueError('Prepared scientific source changed')
        pair={'source':str(source),'output_root':config['output_root'],'minimum_break_seconds':14400,
              'authorization':config['authorization'],'jobs':{},'automatic_additional_jobs':False}
        # Both start held. The manifest is committed before releasing job 1.
        for mode,short in [('uniform_dense','uniform'),('xai_dense','xai')]:
            batch=source/f'run_{mode}.sbatch';comment=config['pair_id']+'_'+mode
            command=['sbatch','--parsable','--hold','--no-requeue','--nice=1000',
                     '--job-name=phuc_ft_'+short,'--chdir='+str(source),'--comment='+comment,
                     '--output='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.out')),
                     '--error='+str(ROOT/'logs'/(config['pair_id']+'_'+mode+'_%j.err'))]
            if mode=='xai_dense':command.append('--dependency=afterok:'+pair['jobs']['uniform_dense']['job_id'])
            command.append(str(batch))
            run([command[0],'--test-only',*command[1:]],timeout=45)
            result=run(command,timeout=45).strip().split(';')[0]
            if not result.isdigit():raise ValueError('Slurm did not return an actual numeric job ID')
            pair['jobs'][mode]={'job_id':result,'batch':str(batch),'comment':comment}
            # A partial submission receipt remains available if the second fails.
            save(source/'pair_manifest.json',pair)
        first=pair['jobs']['uniform_dense']['job_id']
        run(['scontrol','release',first],timeout=30)
        after=project_queue()
        expected={j['job_id'] for j in pair['jobs'].values()}
        if not expected.issubset({j['job_id'] for j in after}):raise ValueError('Could not verify both submitted jobs')
        receipt={'pair_id':config['pair_id'],**pair,'prepared':prepared,
                 'submitted_at_server_local':datetime.now().isoformat(),'queue_after':after,
                 'second_job_initially_held':True,'second_release':'Only after successful uniform run, delayed by 4h+5min and afterok dependency; startup checks >=4h since first EndTime',
                 'requeue':False,'old_random_job_308698_untouched':True}
        save(receipt_path,receipt)
        return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submit',action='store_true');a=p.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not source.resolve().is_relative_to(ROOT/'projects'):raise ValueError('Wrong deployment source root')
    value=submit(source) if a.submit else prepare(source)
    print(json.dumps(value),flush=True)


if __name__=='__main__':main()
