"""Verify immutable cached features and submit the 30-run Linear CE/LA study."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args=parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',args.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='streetclip_linear_la_'+args.stamp
    files=['geofusion/streetclip_linear_la.py','hpc/run_streetclip_linear_la_35gb.sbatch',
           'tests/test_streetclip_linear_la.py','tests/test_foundation.py','LINEAR_CE_LA.md']
    expected={rel:digest(ROOT/rel) for rel in files}
    staging=ROOT/'tmp'/name;staging.mkdir(parents=True,exist_ok=True)
    archive=staging/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in files:tar.add(ROOT/rel,arcname=rel,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_lora_rerank_20261113_185850'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
archive=Path({uploaded['path']!r});expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,source,output,archive))
record=root/'logs'/({name!r}+'.submission.json')
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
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
  for rel,digest in expected.items():assert sha(source/rel)==digest,rel
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  batch=source/'hpc/run_streetclip_linear_la_35gb.sbatch'
  python=root/'envs/foundation_v3/bin/python'
  subprocess.run(['bash','-n',str(batch)],check=True)
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_linear_la.py',
    'tests/test_foundation.py::test_logit_adjustment_sign_and_no_adjustment_at_inference',
    'tests/test_foundation.py::test_interrupted_head_resumes_identically_and_exports_all_labels'],cwd=source,check=True)
  verify="""
from pathlib import Path
from geobaseline.io import load_prepared,file_sha256,load_json
from geofusion.prototype_suite import verify_cache
from geofusion.streetclip_linear_la import validate_adapted_source,matched_config
root=Path({REMOTE_ROOT!r})
labels,rows,support,data=load_prepared('artifacts/visual_split')
assert len(rows)==49996 and len(labels)==124 and data['split_counts']=={{'train':34997,'val':7495,'test':7504}}
frozen=root/'runs/streetclip_extensions_20261112_141508/resolution672'
meta=verify_cache(frozen/'features','streetclip',data['manifest_sha256'])
assert meta['images']==49996 and meta['spec']['view']['canvas_width_height']==[672,294]
for seed in (406,407,408):
 matched_config(frozen/f'linear_natural/seed_{{seed}}/best.pt',labels,data['manifest_sha256'],seed)
 checkpoint=root/f'runs/streetclip_extensions_20261112_141508/adapt_selected/lora/seed_{{seed}}/best.pt'
 checksum=file_sha256(checkpoint)
 assert checksum==load_json(checkpoint.parent/'complete.json')['checkpoint_sha256']
 validate_adapted_source(root/f'runs/streetclip_lora_rerank_20261113_185850/features/seed_{{seed}}',rows,data['manifest_sha256'],seed,checksum)
print('Frozen and three seed-specific adapted caches verified')
"""
  subprocess.run([str(python),'-c',verify],cwd=source,check=True)
  assert not output.exists(),'Choose a separate output'
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_LINEAR_LA_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phucdt_linear_la','--export',env,
           '--output='+log+'.out','--error='+log+'.err',str(batch)]
  subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  p=subprocess.run(command,capture_output=True,text=True,check=True)
  job=p.stdout.strip().split(';')[0];assert job.isdigit(),p.stdout
  value={{'job_id':job,'source':str(source),'output':str(output),'gpu':'H200 MIG 2g.35gb',
          'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
          'families':['frozen672','lora672'],'taus':[0,.25,.5,.75,1],'seeds':[406,407,408],
          'head_training_runs':30,'input':'Verified cached embeddings only; encoders and rerank unchanged',
          'time_limit':'02:00:00','checks':'Linear gradients, LA sign, seed/cache provenance, head resume, real cache hashes, bash and Slurm preflight'}}
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\\n');temp.replace(record)
  print(json.dumps(value))
''',timeout=180)
    (ROOT/'artifacts'/f'{name}.deployment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
