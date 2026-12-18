"""Build a new immutable source, preflight, then submit the authorized pair."""
import argparse
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    p.add_argument('--submit',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',a.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='fulltrain_dense_pair_'+a.stamp
    source=REMOTE_ROOT+'/projects/'+name;output=REMOTE_ROOT+'/runs/'+name
    local=ROOT/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'artifacts/fulltrain_dense_20261211_preflight.json').read_text(encoding='utf8'))
    if not all(old['source_files'].values()) or abs(old['baseline_macro_f1']-.6528757056427338)>1e-12:
        raise ValueError('Require verified full-train inputs before preparing jobs')
    request={'pair_id':name,'root':REMOTE_ROOT,'base_run':old['base_run'],
             'prepared':source+'/artifacts/streetclip_visual_split_20261110',
             'models_root':REMOTE_ROOT+'/models/foundation_v3','output_root':output,
             'expected_inputs':old['expected_inputs'],'batch_size':4,'workers':4,
             'cache_storage':'node-local temporary float32 arrays; hashes retained with final results',
             'authorization':'Explicit user request in this conversation on 2026-12-11: create and submit two jobs in order (1) 65.29% + uniform dense (2) 65.29% + XAI dense. Earlier one-MIG/no-back-to-back rule retained with a minimum four-hour break. No other jobs authorized.'}
    (local/'deployment_request.json').write_text(json.dumps(request,indent=2)+'\n',encoding='utf8')
    files={n:ROOT/n for n in ['geofusion/fulltrain_dense_features.py','geofusion/fulltrain_dense_study.py',
        'geofusion/fulltrain_dense_schedule.py','tests/test_fulltrain_dense.py','tests/test_fulltrain_dense_schedule.py','tests/test_streetclip_xai_regions.py',
        'hpc/prepare_fulltrain_dense_pair_remote.py']}
    files['deployment_request.json']=local/'deployment_request.json'
    expected={n:digest(path) for n,path in files.items()}
    archive=local/'overlay.tar.gz'
    if not (local/'prepared.json').exists():
        with tarfile.open(archive,'w:gz') as tar:
            for n,path in files.items():tar.add(path,arcname=n,recursive=False)
        uploaded=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
        bootstrap=f'''
import hashlib,json,shutil,subprocess,tarfile,os
from pathlib import Path
root=Path({REMOTE_ROOT!r});source=Path({source!r});old=Path({old['source']!r});expected={expected!r}
if not source.exists():
 source.mkdir()
 for folder in ['geofusion','geobaseline']:
  shutil.copytree(old/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copytree(old/'artifacts/streetclip_visual_split_20261110',source/'artifacts/streetclip_visual_split_20261110')
 (source/'tests').mkdir();(source/'hpc').mkdir()
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
for name,wanted in expected.items():
 with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,name
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_fulltrain_dense_pair_remote.py')],cwd=source,env=env,capture_output=True,text=True,timeout=600)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        prepared=remote_python(bootstrap,timeout=660)
        (local/'prepared.json').write_text(json.dumps(prepared,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(json.dumps({'prepared':prepared},ensure_ascii=False),flush=True)
    if a.submit:
        code=f'''
import os,json,subprocess
from pathlib import Path
source=Path({source!r});root=Path({REMOTE_ROOT!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
env.pop('CUDA_VISIBLE_DEVICES',None)  # Let Slurm export the allocated MIG device.
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_fulltrain_dense_pair_remote.py'),'--submit'],cwd=source,env=env,capture_output=True,text=True,timeout=180)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        result=remote_python(code,timeout=210)
        (local/'deployment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print(json.dumps({'submitted':result},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
