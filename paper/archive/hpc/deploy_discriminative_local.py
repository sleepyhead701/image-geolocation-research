"""Deploy one frozen-cache CPU study for candidate-discriminative local evidence."""
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--submit',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',a.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='discriminative_local_'+a.stamp;source=REMOTE_ROOT+'/projects/'+name;output=REMOTE_ROOT+'/runs/'+name
    local=ROOT/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    frozen_path=ROOT/'configs/current_best_baseline.json';frozen=json.loads(frozen_path.read_text())
    old=json.loads((ROOT/'artifacts/candidate_study_20261212_154729/no_break_20261213_004228/study.json').read_text())
    candidate=REMOTE_ROOT+'/runs/candidate_study_20261212_154729'
    hashes=remote_python('''
from pathlib import Path
import hashlib,json
base=Path('/datastore/binhvp/DinhThienPhuc/runs/candidate_study_20261212_154729/adaptive');result={}
for seed in [406,407,408]:
 for split in ['val','test']:
  for name in ['scores.npz','complete.json']:
   key=f'seed_{seed}/handoff/{split}/{name}'
   with (base/key).open('rb') as f:result[key]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(result))
''',timeout=45)
    request={k:old[k] for k in ['root','base_run','uniform_run','expected_inputs','expected_uniform','models_root']}
    request.update(study_id=name,output_root=output,prepared=source+'/artifacts/streetclip_visual_split_20261110',
        candidate_run=candidate,expected_handoff=hashes,frozen_baseline=source+'/frozen_baseline.json',
        frozen_baseline_sha256=digest(frozen_path),seeds=[406,407,408],
        coefficient_grid=[0.,.125,.25,.5,.75,1.,1.5],temperature_grid=[.1,.2,.5,1.,2.,5.,10.,25.],
        authorization='User request on 2026-12-13: read the local-evidence illustration, find related papers, implement and submit hypothesis-testing experiments. Phase 1 E0-E5 runs first without neural attention training, using frozen Top10 baseline/three seeds/cache. This authorizes exactly one CPU-only Slurm study now, no automatic follow-up jobs.',
        protocol='E0 frozen; E0_retuned matched coefficient control; E1 mean raw logits; E2 max; E3 uniform pair matched to mean by alpha_raw=0.9*gamma; E4 softmax-absolute-difference pair evidence replaces local; E5 adds it to frozen local. Per-seed validation settings; all seeds sealed before test. No encoder/head updates. Final Top5 from frozen global Top10.',
        baseline_macro_f1_mean=frozen['test_summary_fraction_units']['macro_f1_supported_mean'])
    request_path=local/'deployment_request.json';request_path.write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    names=['geofusion/discriminative_local.py','geofusion/discriminative_local_study.py','geofusion/discriminative_local_job_guard.py',
        'hpc/prepare_discriminative_local_remote.py','hpc/prepare_fulltrain_dense_pair_remote.py',
        'tests/test_discriminative_local.py','tests/test_candidate_study.py','research/discriminative_local_evidence_20261213.txt']
    files={n:ROOT/n for n in names};files['deployment_request.json']=request_path;files['frozen_baseline.json']=frozen_path
    expected={n:digest(path) for n,path in files.items()};parent=REMOTE_ROOT+'/projects/candidate_study_20261212_154729'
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
 (source/'hpc').mkdir();(source/'tests').mkdir();(source/'research').mkdir()
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
for n,wanted in expected.items():
 with (source/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,n
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_discriminative_local_remote.py')],cwd=source,env=env,capture_output=True,text=True,timeout=660)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        receipt=remote_python(code,timeout=700);(local/'prepared.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'prepared',**receipt}),flush=True)
    if a.submit:
        code=f'''
from pathlib import Path
import json,subprocess,os
root=Path({REMOTE_ROOT!r});source=Path({source!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_discriminative_local_remote.py'),'--submit'],cwd=source,env=env,capture_output=True,text=True,timeout=120)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        receipt=remote_python(code,timeout=150);(local/'deployment.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'submitted',**receipt}),flush=True)


if __name__=='__main__':main()
