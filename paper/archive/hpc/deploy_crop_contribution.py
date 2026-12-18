"""Submit one CPU-only crop ablation after any already-running study job."""

import argparse
from datetime import datetime
import json
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


SETUP = r'''
import fcntl, hashlib, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
from datetime import datetime

request=json.load(sys.stdin)
root=Path(request['root']); source=Path(request['source']); output=Path(request['output'])
parent=root/'projects/discriminative_local_20261213_154254'
assert source.parent==root/'projects' and output.parent==root/'runs'
source.mkdir(exist_ok=True)
with (source/'submission.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    def run(args, timeout=45, env=None):
        p=subprocess.run(args,cwd=source,env=env,capture_output=True,text=True,timeout=timeout)
        if p.returncode:raise RuntimeError(f'{args[0]} failed:\n{p.stdout}\n{p.stderr}')
        return p.stdout.strip()

    def save(path, value):
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

    receipt=source/'submission.json'
    if not receipt.exists():
        for folder in ('geofusion','geobaseline','tests','hpc'):
            shutil.copytree(parent/folder,source/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        expected=request['files']
        with tarfile.open(request['archive']) as tar:
            if {m.name for m in tar.getmembers()}!=set(expected) or not all(m.isfile() for m in tar.getmembers()):
                raise ValueError('Unexpected deployment archive contents')
            tar.extractall(source,filter='data')
        hashes={str(p.relative_to(source)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
                for directory in ('geofusion','geobaseline','hpc','tests') for p in (source/directory).glob('*.py')}
        if any(hashes[n]!=sha for n,sha in expected.items()):raise ValueError('Source checksum differs')
        config=json.loads((parent/'study.json').read_text())
        config['output_root']=str(output)
        config['source_snapshot_sha256']=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        save(source/'study.json',config)
        py=str(root/'envs/foundation_v3/bin/python')
        python_path=str(source)+':'+str(root/'envs/lt_soups_deps_20261201')
        env=dict(os.environ,PYTHONPATH=python_path,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
                 OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
        test=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_crop_contribution_study.py'], 120, env)
        smoke=json.loads(run([py,'-m','geofusion.crop_contribution_study','--config',str(source/'study.json'),
                              '--validation-only'],180,env).splitlines()[-1])
        batch=source/'run_crop_contribution.sbatch'
        batch.write_text('\n'.join(['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal','#SBATCH --qos=mig2-35',
            '#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --mem=16G','#SBATCH --time=00:15:00',
            'set -eo pipefail', f'source {root}/projects/geoguessr/hpc/environment.sh','set -u',f'cd {source}',
            f'export PYTHONPATH={python_path}',
            'export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4',
            f'{py} -m geofusion.discriminative_local_job_guard --manifest {receipt}',
            f'exec timeout --kill-after=30s 12m {py} -u -m geofusion.crop_contribution_study --config {source}/study.json'])+'\n')
        run(['bash','-n',str(batch)])
        from importlib import import_module
        sys.path.insert(0,str(source))
        jobs=import_module('hpc.prepare_fulltrain_dense_pair_remote').project_queue()
        known_previous={'405100':'learned_local_20261214_133200'}
        wait_for=[]
        for job in jobs:
            jid=job['job_id']; fields=job['fields']
            if jid=='308698' and fields.get('Reason')=='JobHeldUser':continue
            if known_previous.get(jid)!=fields.get('Comment') or jid not in known_previous:
                raise ValueError('Another project allocation requires inspection: '+jid)
            wait_for.append(jid)
        comment=source.name
        dep=['--dependency=afterany:'+':'.join(wait_for),'--kill-on-invalid-dep=yes'] if wait_for else []
        args=['--parsable','--hold','--no-requeue','--nice=1000','--job-name=phuc_crop_ablation',
              '--comment='+comment,'--chdir='+str(source),'--output='+str(root/'logs'/(comment+'_%j.out')),
              '--error='+str(root/'logs'/(comment+'_%j.err')),*dep,str(batch)]
        run(['sbatch','--test-only',*args])
        jid=run(['sbatch',*args]).split(';')[0]
        assert jid.isdigit()
        save(receipt,{'job_id':jid,'source':str(source),'batch':str(batch),'comment':comment,'output_root':str(output),
              'dependency_job_ids':wait_for,'gpu_requested':False,'cpus':4,'memory':'16G','max_walltime_minutes':15,
              'source_snapshot_sha256':config['source_snapshot_sha256'],'validation_smoke':smoke,
              'tests':test,'submitted_at':datetime.now().astimezone().isoformat(),'released':False})

    record=json.loads(receipt.read_text())
    if not record['released']:
        detail=run(['scontrol','show','job','-o',record['job_id']])
        if ('Comment='+record['comment']+' ') not in detail or ('Command='+record['batch']+' ') not in detail:
            raise ValueError('Refusing to release an unrelated job')
        if 'Reason=JobHeldUser' in detail:run(['scontrol','release',record['job_id']])
        record['released']=True
        save(receipt,record)
    print(json.dumps(record))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not (len(args.stamp)==15 and args.stamp[8]=='_' and args.stamp.replace('_','').isdigit()):
        raise ValueError('Expected a date/time stamp YYYYMMDD_HHMMSS')
    name = 'crop_contribution_'+args.stamp
    artifacts = ROOT/'artifacts'/name
    artifacts.mkdir(parents=True,exist_ok=True)
    filenames = ['geofusion/crop_contribution_study.py','tests/test_crop_contribution_study.py']
    expected = {filename:digest(ROOT/filename) for filename in filenames}
    archive = artifacts/'overlay.tar.gz'
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as bundle:
            for filename in filenames:
                bundle.add(ROOT/filename,arcname=filename,recursive=False)
    remote_archive = upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    request = {'root':REMOTE_ROOT,'source':f'{REMOTE_ROOT}/projects/{name}',
               'output':f'{REMOTE_ROOT}/runs/{name}','archive':remote_archive['path'],'files':expected}
    payload = artifacts/'request.json'
    payload.write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    with payload.open('rb') as stream:
        record = remote_python(SETUP, stdin=stream, timeout=420)
    (artifacts/'deployment.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record))


if __name__=='__main__':
    main()
