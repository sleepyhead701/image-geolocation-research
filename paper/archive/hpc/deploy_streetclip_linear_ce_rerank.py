"""Verify an isolated three-seed linear CE rerank snapshot and submit one MIG job."""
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
    name = 'streetclip_linear_ce_rerank_'+args.stamp
    files = ['geofusion/streetclip_linear_ce_rerank.py', 'geofusion/streetclip_linear_la_rerank.py',
             'hpc/run_streetclip_linear_ce_rerank_35gb.sbatch',
             'hpc/deploy_streetclip_linear_ce_rerank.py',
             'tests/test_streetclip_linear_ce_rerank.py', 'tests/test_streetclip_linear_la_rerank.py',
             'tests/test_streetclip_lora_rerank.py', 'tests/test_streetclip_linear_la.py',
             'tests/test_foundation.py', 'STREETCLIP_LINEAR_CE_RERANK.md']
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
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_linear_la_rerank_20261119_194450'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
archive=Path({uploaded['path']!r});expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,source,output,archive))
record=root/'logs'/({name!r}+'.submission.json')
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():print(record.read_text())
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
  batch=source/'hpc/run_streetclip_linear_ce_rerank_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  tests=['tests/test_streetclip_linear_ce_rerank.py', 'tests/test_streetclip_linear_la_rerank.py',
         'tests/test_streetclip_lora_rerank.py', 'tests/test_streetclip_linear_la.py',
         'tests/test_foundation.py::test_logit_adjustment_sign_and_no_adjustment_at_inference']
  subprocess.run([str(python),'-m','pytest','-q',*tests],cwd=source,check=True)
  verify="""
from pathlib import Path
from geobaseline.io import load_prepared
from geofusion.streetclip_linear_ce_rerank import verify_inputs, CE_CONFIG
from geofusion.residual_cache import atomic_json
root=Path({REMOTE_ROOT!r})
labels,rows,support,data=load_prepared('artifacts/visual_split')
assert len(labels)==124 and len(rows)==49996 and data['split_counts']=={{'train':34997,'val':7495,'test':7504}}
assert CE_CONFIG['tau']==0. and CE_CONFIG['epochs']==60
proof=verify_inputs(root/'runs/streetclip_linear_la_20261113_231849',
 root/'runs/streetclip_lora_rerank_20261113_185850',
 root/'runs/streetclip_extensions_20261112_141508/adapt_selected',
 root/'runs/streetclip_linear_la_rerank_20261119_194450',labels,rows,data)
atomic_json(Path('verified_real_inputs.json'),proof)
print('Verified all 3 CE heads, seed-specific LoRA/crop caches and both LA references')
"""
  subprocess.run([str(python),'-c',verify],cwd=source,check=True)
  assert not output.exists(),'Choose a separate output'
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_LINEAR_CE_RERANK_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phuc_lince_rr','--nice=1000','--comment='+{name!r},
   '--export',env,'--output='+log+'.out','--error='+log+'.err',str(batch)]
  check=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  submitted=subprocess.run(command,capture_output=True,text=True,check=True)
  job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
  value={{'job_id':job,'source':str(source),'output':str(output),'gpu':'H200 MIG 2g.35gb',
   'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
   'seeds':[406,407,408],'global_head':'linear_ce','global_tau':0.,'local_tau':0.,
   'local_head':'cosine + classwise E2 pooling','local_head_training_runs':3,'local_epochs':60,
   'time_limit':'04:00:00','nice':1000,'reference_jobs':['26051','23357','65542'],
   'selection':'Per-seed validation epoch/lambda, all sealed before test',
   'full_split':{{'train':34997,'val':7495,'test':7504}},
   'feature_extraction':'Existing seed-specific LoRA672 global/crop cache; no encoder/global head training',
   'slurm_preflight':check.stderr.strip(),
   'source_overlay_sha256':{uploaded['sha256']!r},'snapshot_sha256':sha(source/'snapshot_sha256.json'),
   'verified_real_inputs_sha256':sha(source/'verified_real_inputs.json'),
   'checks':'CE loss/gradient, three-seed integration, fixed candidates, resume, replay, real input hashes, Bash, Slurm'}}
  temporary=record.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\\n');temporary.replace(record)
  queue=subprocess.run(['squeue','-h','-j',job,'-o','%i|%T|%M|%R'],capture_output=True,text=True)
  value['queue_at_submission']=queue.stdout.strip()
  print(json.dumps(value))
''', timeout=240)
    receipt = ROOT/'artifacts'/f'{name}.deployment.json'
    receipt.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'receipt': str(receipt), **result}), flush=True)


if __name__ == '__main__':
    main()
