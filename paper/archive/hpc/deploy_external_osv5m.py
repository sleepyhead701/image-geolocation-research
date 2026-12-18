"""Verify/deploy the independent benchmark; submit GPU inference only with flag."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit-evaluation',action='store_true')
    parser.add_argument('--stamp',default=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S'))
    args=parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',args.stamp):
        raise ValueError('Use YYYYMMDD_HHMMSS')
    files=['geofusion/external_osv5m.py','geofusion/external_dedup.py','geofusion/external_geometry.py',
           'geofusion/external_evaluate.py','tests/test_external_geolocation.py','tests/test_external_evaluate.py',
           'hpc/prepare_external_osv5m_cpu.sbatch','hpc/evaluate_external_osv5m_35gb.sbatch','EXTERNAL_OSV5M_EVALUATION.md']
    expected={rel:digest(ROOT/rel) for rel in files}
    staging=ROOT/'tmp/external_osv5m_20261119';staging.mkdir(parents=True,exist_ok=True)
    archive=staging/'evaluation_overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in files:tar.add(ROOT/rel,arcname=rel,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/external_osv5m_20261119/evaluation_{digest(archive)[:12]}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r})
base=root/'projects/geoguessr_external_osv5m_20261119'
source=root/'projects'/('geoguessr_external_osv5m_eval_'+{args.stamp!r})
data=root/'data/external_osv5m_cff33609b56b'
prepared=root/'runs/external_osv5m_prepare_20261119'
output=root/'runs'/('external_osv5m_eval_'+{args.stamp!r})
expected={expected!r}
assert source.resolve().is_relative_to(root.resolve())
fresh=not source.exists()
if fresh:
 source.mkdir(parents=True)
 inventory=json.loads((base/'snapshot_sha256.json').read_text())
 for folder in ('geobaseline','geofusion','artifacts'):
  for p in (base/folder).rglob('*'):
   if not p.is_file() or '__pycache__' in p.parts:continue
   assert hashlib.sha256(p.read_bytes()).hexdigest()==inventory[p.relative_to(base).as_posix()]
  shutil.copytree(base/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with (source/'.deploy.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert (data/'downloads_verified.json').exists(),'Pinned source test downloads must finish first'
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  for m in tar.getmembers():
   assert m.isfile() and (source/m.name).resolve().is_relative_to(source.resolve())
   p=source/m.name
   if p.exists() and not fresh:
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected[m.name],m.name
  tar.extractall(source,filter='data')
 snapshot={{p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
  for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts
  and p.name!='snapshot_sha256.json'}}
 (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
 python=root/'envs/foundation_v3/bin/python'
 tests=subprocess.run([str(python),'-m','pytest','-q','tests/test_external_geolocation.py',
  'tests/test_external_evaluate.py','--basetemp',str(root/'tmp'/('pytest_external_'+{args.stamp!r}))],
  cwd=source,capture_output=True,text=True)
 (source/'evaluation_tests.txt').write_text(tests.stdout+'\\n'+tests.stderr)
 if tests.returncode:raise RuntimeError(tests.stdout+'\\n'+tests.stderr)
 verify="""
from pathlib import Path
import cv2
from geobaseline.io import load_prepared
from geofusion.streetclip_xai_rerank import verify_sources
root=Path({REMOTE_ROOT!r})
labels,rows,support,data=load_prepared('artifacts/visual_split')
verify_sources(root/'runs/streetclip_lora_rerank_20261113_185850',
 root/'runs/streetclip_extensions_20261112_141508/adapt_selected',labels,rows,data)
print('Original 64.32% three-seed model, country labels, source split and SIFT verified')
"""
 p=subprocess.run([str(python),'-c',verify],cwd=source,capture_output=True,text=True)
 (source/'evaluation_inputs.txt').write_text(p.stdout+'\\n'+p.stderr)
 if p.returncode:raise RuntimeError(p.stdout+'\\n'+p.stderr)
 batch=source/'hpc/evaluate_external_osv5m_35gb.sbatch'
 subprocess.run(['bash','-n',str(batch)],check=True)
 env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_EXTERNAL_DATA={{data}},GEO_EXTERNAL_PREPARED={{prepared}},GEO_EXTERNAL_OUTPUT={{output}}'
 log=str(root/'logs'/('external_osv5m_eval_'+{args.stamp!r}+'_%j'))
 dependency=[]
 prep_record=json.loads((root/'logs/external_osv5m_prepare_20261119.submission.json').read_text())
 if not (prepared/'complete.json').exists():
  dependency=['--dependency=afterok:'+prep_record['job_id'],'--kill-on-invalid-dep=yes']
 command=['sbatch','--parsable','--job-name=phucdt_osv_external','--export',env,*dependency,
  '--output='+log+'.out','--error='+log+'.err',str(batch)]
 checked=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True)
 if checked.returncode:raise RuntimeError(checked.stdout+'\\n'+checked.stderr)
 value={{'source':str(source),'data':str(data),'prepared':str(prepared),'evaluation_output':str(output),
  'preparation_job':prep_record['job_id'],'preparation_complete':(prepared/'complete.json').exists(),
  'submitted':False,'tests':tests.stdout.strip(),'gpu':'H200 MIG 2g.35gb',
  'dataset_revision':'cff33609b56b54d8743b7ee7a416eb8433e9a681',
  'metadata':json.loads((data/'metadata_summary.json').read_text()),'original_model_job':'23357',
  'original_model_macro_f1':0.6431823491865656,'policy':'fixed-ui-plus-footer',
  'training':False,'external_tuning':False}}
 if {args.submit_evaluation!r}:
  record=root/'logs'/('external_osv5m_eval_'+{args.stamp!r}+'.submission.json')
  if record.exists():value=json.loads(record.read_text())
  else:
   p=subprocess.run(command,capture_output=True,text=True,check=True)
   job=p.stdout.strip().split(';')[0];assert job.isdigit(),p.stdout
   value.update(submitted=True,job_id=job,log=log.replace('%j',job)+'.out',error_log=log.replace('%j',job)+'.err')
   record.write_text(json.dumps(value,indent=2)+'\\n')
 (source/'evaluation_ready.json').write_text(json.dumps(value,indent=2)+'\\n')
 print(json.dumps(value))
''',timeout=240)
    (ROOT/'artifacts/external_osv5m_evaluation.ready.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='metadata'}),flush=True)


if __name__=='__main__':
    main()
