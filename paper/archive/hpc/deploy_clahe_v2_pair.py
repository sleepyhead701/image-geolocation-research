"""Deploy trained-component CLAHE retries; no-break scheduling explicitly approved."""
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--submit',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',a.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='fulltrain_clahe_v2_pair_'+a.stamp;source=REMOTE_ROOT+'/projects/'+name;output=REMOTE_ROOT+'/runs/'+name
    local=ROOT/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'artifacts/fulltrain_clahe_pair_20261212_122951/deployment_request.json').read_text())
    request={k:old[k] for k in ['root','base_run','uniform_run','expected_uniform','expected_inputs','models_root']}
    request.update(pair_id=name,output_root=output,prepared=source+'/artifacts/streetclip_visual_split_20261110',
        batch_size=4,workers=4,minimum_break_seconds=0,user_waived_four_hour_break=True,
        old_clahe_run=REMOTE_ROOT+'/runs/fulltrain_clahe_pair_20261212_122951',
        candidate_manifest=REMOTE_ROOT+'/projects/candidate_study_20261212_154729/chain_manifest.json',
        authorization='Explicit user request on 2026-12-13: fix the epoch-zero CLAHE component bug, rerun both CLAHE jobs and let validation reselect weights; submit and run immediately with no four-hour break. Exactly two retry jobs, sequential, one MIG 35GB at a time. Prioritize these before the held candidate jobs. The no-break exception applies to this retry pair.',
        protocol='Same frozen 65.29% encoder and original heads, same 60-epoch CLAHE head training and preprocessing. Best trained epoch chosen on validation at strictly positive weights, independent of lambda0 baseline fallback. Retain trained component even when standalone weight=0; reuse it for uniform+CLAHE validation-only fusion. All three seeds sealed before test. Separate nonzero-trained-head diagnostic uses its validation-selected positive weight.')
    request_path=local/'deployment_request.json';request_path.write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    names=['geofusion/trained_clahe_head.py','geofusion/fulltrain_clahe_v2.py','geofusion/clahe_v2_schedule.py',
        'geofusion/candidate_schedule.py','hpc/prepare_clahe_v2_pair_remote.py','hpc/prepare_fulltrain_dense_pair_remote.py',
        'tests/test_trained_clahe_head.py','tests/test_fulltrain_clahe_v2.py','tests/test_clahe_v2_schedule.py',
        'tests/test_candidate_study.py','tests/test_fulltrain_clahe.py','tests/test_fulltrain_dense.py',
        'tests/test_fulltrain_dense_schedule.py','tests/test_streetclip_clahe_recovery.py','tests/test_streetclip_crop_experiments.py']
    files={n:ROOT/n for n in names};files['deployment_request.json']=request_path
    expected={n:digest(path) for n,path in files.items()}
    parent=REMOTE_ROOT+'/projects/candidate_study_20261212_154729'
    if not (local/'prepared.json').exists():
        archive=local/'overlay.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for n,path in files.items():tar.add(path,arcname=n,recursive=False)
        uploaded=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
        code=f'''
from pathlib import Path
import hashlib,json,os,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r});source=Path({source!r});parent=Path({parent!r});expected={expected!r}
assert source.resolve().is_relative_to(root/'projects')
if not source.exists():
 source.mkdir()
 for folder in ['geofusion','geobaseline']:
  shutil.copytree(parent/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copytree(parent/'artifacts/streetclip_visual_split_20261110',source/'artifacts/streetclip_visual_split_20261110')
 (source/'tests').mkdir();(source/'hpc').mkdir()
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
for n,wanted in expected.items():
 with (source/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,n
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_clahe_v2_pair_remote.py')],cwd=source,env=env,capture_output=True,text=True,timeout=750)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        prepared=remote_python(code,timeout=800);(local/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'prepared',**prepared}),flush=True)
    if a.submit:
        code=f'''
from pathlib import Path
import json,os,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
env.pop('CUDA_VISIBLE_DEVICES',None)
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_clahe_v2_pair_remote.py'),'--submit'],cwd=source,env=env,capture_output=True,text=True,timeout=210)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        result=remote_python(code,timeout=240);(local/'deployment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'submitted',**result}),flush=True)


if __name__=='__main__':main()
