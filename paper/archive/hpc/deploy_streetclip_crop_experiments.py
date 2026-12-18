"""Verify Release-based crop trials and submit three sequential isolated MIG jobs."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use YYYYMMDD_HHMMSS')
    name = 'streetclip_crop_trials_'+args.stamp
    files = ['geofusion/streetclip_clahe.py', 'geofusion/streetclip_crop_fusion.py',
             'geofusion/streetclip_crop_experiments.py',
             'hpc/run_streetclip_crop_experiment_35gb.sbatch',
             'hpc/deploy_streetclip_crop_experiments.py', 'tests/test_streetclip_crop_experiments.py',
             'tests/test_streetclip_lora_rerank.py', 'tests/test_streetclip_linear_la_rerank.py',
             'STREETCLIP_CLAHE_CROP_FUSION_20261130.md']
    expected = {rel: digest(ROOT/rel) for rel in files}
    staging = ROOT/'tmp'/name
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging/'overlay.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for rel in files:
            tar.add(ROOT/rel, arcname=rel, recursive=False)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result = remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geobench_20261121_143145'
source=root/'projects'/('geoguessr_'+{name!r})
archive=Path({uploaded['path']!r});expected={expected!r}
record=root/'logs'/({name!r}+'.submission.json')
assert all(p.resolve().is_relative_to(root) for p in (original,source,archive,record))
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def record_value(value):
 temporary=record.with_suffix('.tmp')
 temporary.write_text(json.dumps(value,indent=2)+'\\n');temporary.replace(record)
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists() and json.loads(record.read_text()).get('submitted_all'):
  print(record.read_text())
 else:
  if not source.exists():
   source.mkdir(parents=True)
   inventory=json.loads((original/'snapshot_sha256.json').read_text())
   for folder in ('geobaseline','geofusion','artifacts'):
    for path in (original/folder).rglob('*'):
     if not path.is_file() or '__pycache__' in path.parts:continue
     rel=path.relative_to(original).as_posix()
     assert rel in inventory and sha(path)==inventory[rel],rel
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  python=root/'envs/foundation_v3/bin/python'
  batch=source/'hpc/run_streetclip_crop_experiment_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  test_env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_crop_experiments.py',
      'tests/test_streetclip_lora_rerank.py','tests/test_streetclip_linear_la_rerank.py'],
      cwd=source,env=test_env,check=True)
  verify="""
from pathlib import Path
import json,cv2,torch
from geobaseline.io import load_json,load_prepared
from geofusion.streetclip_crop_experiments import verify_sources,MANIFEST,COUNTS
from geofusion.streetclip_crop_fusion import CropFusion
from geofusion.residual_cache import atomic_json
root=Path({REMOTE_ROOT!r})
labels,rows,support,data=load_prepared('artifacts/streetclip_visual_split_20261110')
assert len(labels)==124 and len(rows)==49996 and data['split_counts']==COUNTS and data['manifest_sha256']==MANIFEST
proof=verify_sources(root/'runs/geobench_20261121_143145/ours',labels,rows,data)
native=root/'models/foundation_v3/streetclip_e3561ba2ad9b'
assert load_json(native/'verified_weights.json')==proof['406']['native_weights']
assert (root/'data/compressed_dataset').is_dir()
budgets={{}}
for mode in ('crop_gate','candidate_gate'):
 models=[CropFusion(768,124,torch.ones(124,768),key) for key in (mode,mode+'_mlp_control')]
 counts=[sum(p.numel() for p in m.parameters()) for m in models]
 assert counts[0]==counts[1]
 budgets[mode]=counts[0]
atomic_json(Path('verified_real_inputs.json'),{{'proof':proof,'opencv':cv2.__version__,'parameter_budgets':budgets}})
print(json.dumps({{'real_release_verified':True,'parameter_budgets':budgets,'opencv':cv2.__version__}}))
"""
  subprocess.run([str(python),'-c',verify],cwd=source,env=test_env,check=True)
  value=json.loads(record.read_text()) if record.exists() else {{
   'name':{name!r},'source':str(source),'baseline':str(root/'runs/geobench_20261121_143145/ours'),
   'baseline_release':'streetclip-lora672-rerank-v1','baseline_macro_f1':'64.33%',
   'source_overlay_sha256':{uploaded['sha256']!r},'snapshot_sha256':sha(source/'snapshot_sha256.json'),
   'real_inputs_sha256':sha(source/'verified_real_inputs.json'),
   'seeds':[406,407,408],'full_split':{{'train':34997,'val':7495,'test':7504}},
   'gpu_per_job':'H200 MIG 2g.35gb','cpus_per_job':4,'host_memory':'16G','nice':1000,
   'epochs_per_head':60,'local_heads_per_job':6,'jobs':[],'submitted_all':False,
   'scheduling':'fusion -> candidate -> clahe; afterany ensures at most one trial GPU at once',
   'selection':'Validation-only epoch/lambda and variant, sealed for every seed before test',
   'checks':'Unit/integration, Lab/UI preservation, atomic CLAHE resume, fusion resume, matched parameters, frozen Release hashes, Bash and Slurm'}}
  for method,time_limit in [('fusion','08:00:00'),('candidate','08:00:00'),('clahe','24:00:00')]:
   prior=next((j for j in value['jobs'] if j['method']==method),None)
   if prior:continue
   output=root/'runs'/({name!r}+'_'+method)
   assert output.resolve().is_relative_to(root) and not output.exists(),'Use an isolated output'
   env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_CROP_METHOD={{method}},GEO_CROP_OUTPUT={{output}}'
   log=str(root/'logs'/({name!r}+'_'+method+'_%j'))
   command=['sbatch','--parsable','--job-name=phuc_crop_'+method,'--nice=1000','--time='+time_limit,
    '--comment='+{name!r}+'_'+method,'--export',env,'--output='+log+'.out','--error='+log+'.err']
   dependency=value['jobs'][-1]['job_id'] if value['jobs'] else None
   if dependency:command.append('--dependency=afterany:'+dependency)
   command.append(str(batch))
   subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
   submitted=subprocess.run(command,capture_output=True,text=True,check=True)
   job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
   value['jobs'].append({{'method':method,'job_id':job,'output':str(output),'dependency_afterany':dependency,
    'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err','time_limit':time_limit}})
   record_value(value)
  value['submitted_all']=True
  record_value(value)
  ids=','.join(j['job_id'] for j in value['jobs'])
  queue=subprocess.run(['squeue','-h','-j',ids,'-o','%i|%T|%M|%R'],capture_output=True,text=True)
  value['queue_at_submission']=queue.stdout.strip()
  print(json.dumps(value))
''', timeout=300)
    receipt = ROOT/'artifacts'/f'{name}.deployment.json'
    receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'receipt':str(receipt),**result}),flush=True)


if __name__ == '__main__':
    main()
