"""Deploy an isolated snapshot for the three explicitly requested candidate jobs."""
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--submit',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',a.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='candidate_study_'+a.stamp;source=REMOTE_ROOT+'/projects/'+name;output=REMOTE_ROOT+'/runs/'+name
    local=ROOT/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'artifacts/fulltrain_clahe_pair_20261212_122951/deployment_request.json').read_text())
    request={k:old[k] for k in ['root','base_run','uniform_run','expected_uniform','expected_inputs','models_root']}
    request.update(study_id=name,output_root=output,prepared=source+'/artifacts/streetclip_visual_split_20261110',
        batch_size=4,workers=4,epochs=60,ranking_alpha=.5,margin=1.,hard_negatives=2,
        authorization='Explicit user request on 2026-12-12: one candidate-aware ranking-loss job, one adaptive candidate selection job, and one combining both. Adaptive first as requested preference, then ranking, then combined. Exactly three new jobs, after existing CLAHE pair; one project allocation at a time and >=4h GPU-free between jobs. No requeue or extra Slurm jobs.',
        protocol='Base 65.29% plus completed uniform head (65.72% reference). Encoder frozen. Adaptive uses frozen G+lambda*L+beta*D and global Top5/10/20/all or heuristic K. Ranking jointly warm-starts local/dense head copies: LA-CE124 control and LA-CE124+0.5*listwise/pairwise raw-score Top5 loss, only eligible train examples. Combined reuses selected ranking score tables on CPU. Validation-only selections across all three seeds before test.',
        references={'GeoRanker':'https://proceedings.nips.cc/paper_files/paper/2025/hash/19b30d80dbb996efe36fd51a702800b7-Abstract-Conference.html',
                    'relationship':'Inspired country-level ranking experiment, not a reproduction of GeoRanker GPS/VLM distance ranking; adaptive heuristic has no conformal coverage guarantee.'})
    request_path=local/'deployment_request.json';request_path.write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    names=['geofusion/candidate_methods.py','geofusion/candidate_study.py','geofusion/candidate_schedule.py',
        'hpc/prepare_candidate_study_remote.py','hpc/prepare_fulltrain_dense_pair_remote.py','tests/test_candidate_study.py',
        'tests/test_fulltrain_clahe.py','tests/test_fulltrain_dense.py','tests/test_fulltrain_dense_schedule.py',
        'tests/test_streetclip_clahe_recovery.py','tests/test_streetclip_crop_experiments.py']
    files={n:ROOT/n for n in names};files['deployment_request.json']=request_path
    expected={n:digest(f) for n,f in files.items()}
    parent=REMOTE_ROOT+'/projects/fulltrain_clahe_pair_20261212_122951'
    if not (local/'prepared.json').exists():
        archive=local/'overlay.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for n,f in files.items():tar.add(f,arcname=n,recursive=False)
        uploaded=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
        code=f'''
from pathlib import Path
import hashlib,os,json,shutil,subprocess,tarfile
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
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_candidate_study_remote.py')],cwd=source,env=env,capture_output=True,text=True,timeout=660)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        prepared=remote_python(code,timeout=700);(local/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'prepared',**prepared}),flush=True)
    if a.submit:
        code=f'''
from pathlib import Path
import json,os,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
env.pop('CUDA_VISIBLE_DEVICES',None)
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_candidate_study_remote.py'),'--submit'],cwd=source,env=env,capture_output=True,text=True,timeout=180)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        result=remote_python(code,timeout=210);(local/'deployment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'submitted',**result}),flush=True)


if __name__=='__main__':main()
