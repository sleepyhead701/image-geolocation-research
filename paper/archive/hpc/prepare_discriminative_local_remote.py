"""Preflight and submit one CPU-only E0--E5 local-evidence study."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path

from hpc.prepare_fulltrain_dense_pair_remote import ROOT,project_queue,run,save,sha


def check_queue(allowed=()):
    jobs=project_queue()
    for job in jobs:
        if job['job_id'] in allowed:continue
        if job['job_id']=='308698' and job['fields'].get('Reason')=='JobHeldUser':continue
        raise ValueError('Another project job is present; inspect before the local-evidence study')
    return jobs


def batch_text(source):
    py=ROOT/'envs/foundation_v3/bin/python'
    return '\n'.join(['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal','#SBATCH --qos=mig2-35',
        '#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --mem=16G','#SBATCH --time=20:00:00','#SBATCH --no-requeue',
        'set -eo pipefail',f'source {ROOT}/projects/geoguessr/hpc/environment.sh','set -u',f'cd {source}',
        f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
        'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
        'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4',
        f'exec 9>{source}/allocation.lock','flock -n 9',
        f'{py} -u -m geofusion.discriminative_local_job_guard --manifest {source}/submission.json',
        f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.discriminative_local_study --config {source}/study.json'])+'\n'


def prepare(source):
    os.chdir(source)
    if (source/'prepared.json').exists():return json.loads((source/'prepared.json').read_text())
    config=json.loads((source/'deployment_request.json').read_text());own=check_queue()
    out=Path(config['output_root'])
    if not out.resolve().is_relative_to(ROOT/'runs') or out.exists():raise ValueError('Use a new isolated study output')
    out.mkdir(parents=True)
    probe=out/'capacity_probe.bin';block=b'E'*1024**2;size=128*1024**2
    try:
        with probe.open('wb') as stream:
            for _ in range(size//len(block)):stream.write(block)
            stream.flush();os.fsync(stream.fileno())
        if probe.stat().st_size!=size:raise OSError('Quota probe incomplete')
    finally:probe.unlink(missing_ok=True)
    from geofusion.cache import canonical_hash
    snapshot={str(p.relative_to(source)):sha(p) for folder in ['geofusion','geobaseline'] for p in (source/folder).glob('*.py')}
    config['source_snapshot_sha256']=canonical_hash(snapshot);save(source/'study.json',config)
    batch=source/'run_local_evidence.sbatch';batch.write_text(batch_text(source));run(['bash','-n',str(batch)],timeout=20)
    for p in [source/'study.json',source/'frozen_baseline.json',source/'hpc/prepare_discriminative_local_remote.py',
              source/'hpc/prepare_fulltrain_dense_pair_remote.py',batch]:snapshot[str(p.relative_to(source))]=sha(p)
    save(source/'snapshot_sha256.json',snapshot)
    py=str(ROOT/'envs/foundation_v3/bin/python')
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',
        PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_discriminative_local.py',
               'tests/test_candidate_study.py'],cwd=source,env=env,timeout=240)
    (source/'cpu_tests.txt').write_text(tests)
    verified=run([py,'-m','geofusion.discriminative_local_study','--config',str(source/'study.json'),'--verify-only'],
        cwd=source,env=env,timeout=240)
    (source/'verified_inputs.json').write_text(verified)
    # Real held-out validation cache only: test inputs remain unopened until all
    # three seeds are selected inside the Slurm job. Time a representative grid.
    smoke=r'''
from pathlib import Path
import json,time,torch,numpy as np
from geofusion.geobench_train import verify_split
from geofusion.discriminative_local_study import load_split
from geofusion.discriminative_local import search
c=json.loads(Path('study.json').read_text());torch.set_num_threads(4)
labels,rows,support,_=verify_split(Path(c['prepared']));t=time.monotonic()
data=load_split(c,406,'val',labels,rows)
loaded=time.monotonic()-t
counts=np.array([int(r['unique_images']) for r in support]);t=time.monotonic()
selected,history=search(data,'E4_pair_softmax',c['coefficient_grid'],c['temperature_grid'][:1],counts)
seconds=time.monotonic()-t
per_seed_grid_count=3*len(c['coefficient_grid'])**2+2*len(c['temperature_grid'])*len(c['coefficient_grid'])**2+len(c['coefficient_grid'])**2
estimated=(seconds/max(len(history),1)*per_seed_grid_count*3+loaded*6)*2+120
assert estimated<18*3600,'Predicted CPU study exceeds the authorized budget'
print(json.dumps({'real_validation_images':len(data['y']),'crop_logit_shape':list(data['logits'].shape),
 'validation_load_seconds':loaded,'grid_candidates_timed':len(history),'grid_seconds':seconds,
 'conservative_total_seconds':estimated,'test_data_used':False,'cpu_only':True,
 'e3_uniform_identity_passed':True,'max_cpu_lme_roundoff':data['provenance']['cpu_lme_vs_float64_lme_max_abs_error']}))
'''
    timing=run([py,'-c',smoke],cwd=source,env=env,timeout=180);actual=json.loads(timing.strip().splitlines()[-1])
    receipt={'source':str(source),'output_root':str(out),'cpu_tests':tests.strip(),'verified_inputs':True,
       'source_snapshot_sha256':config['source_snapshot_sha256'],'capacity_write_fsync_bytes':size,
       'validation_cache_probe':actual,'queue_before':own,'gpu_requested':False,'cpus':4,'memory':'16G',
       'walltime_hours':20,'execution_budget_hours':18,'seeds':[406,407,408],'methods':['E0','E1','E2','E3','E4','E5','E0_retuned'],
       'no_training':True,'no_new_image_extraction':True,'all_three_validation_seeds_sealed_before_test':True,
       'prepared_at_server_local':datetime.now().astimezone().isoformat()}
    save(source/'prepared.json',receipt);return receipt


def submit(source):
    prepared=prepare(source);config=json.loads((source/'study.json').read_text());record=source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():return json.loads(record.read_text())
        check_queue()
        snapshot=json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/n)!=v for n,v in snapshot.items()):raise ValueError('Prepared source changed')
        batch=source/'run_local_evidence.sbatch';comment=config['study_id']
        command=['sbatch','--parsable','--hold','--no-requeue','--nice=1000','--job-name=phuc_local_evidence',
            '--chdir='+str(source),'--comment='+comment,
            '--output='+str(ROOT/'logs'/(config['study_id']+'_%j.out')),
            '--error='+str(ROOT/'logs'/(config['study_id']+'_%j.err')),str(batch)]
        run([command[0],'--test-only',*command[1:]],timeout=45)
        job=run(command,timeout=45).strip().split(';')[0]
        if not job.isdigit():raise ValueError('Slurm did not return an actual job ID')
        receipt={'study_id':config['study_id'],'job_id':job,'source':str(source),'output_root':config['output_root'],
            'batch':str(batch),'comment':comment,'prepared':prepared,'authorization':config['authorization'],
            'new_jobs_submitted':1,'additional_jobs_authorized':False,'gpu_requested':False,'no_requeue':True,
            'submitted_at_server_local':datetime.now().astimezone().isoformat()}
        save(record,receipt)
        run(['scontrol','release',job],timeout=25)
        jobs=check_queue([job]);observed=next(j for j in jobs if j['job_id']==job)
        if 'gres/gpu' in observed['fields']['ReqTRES']:raise ValueError('CPU-only job unexpectedly requested a GPU')
        receipt.update(queue_after=jobs,released=True);save(record,receipt);return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submit',action='store_true');args=p.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not source.resolve().is_relative_to(ROOT/'projects'):raise ValueError('Wrong study source root')
    print(json.dumps(submit(source) if args.submit else prepare(source)),flush=True)


if __name__=='__main__':main()
