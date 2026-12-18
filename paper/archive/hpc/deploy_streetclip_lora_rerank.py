"""Deploy, verify, and submit a separate three-seed adapted-encoder rerank job."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args=parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',args.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='streetclip_lora_rerank_'+args.stamp
    files=['geofusion/streetclip_lora_rerank.py','geofusion/streetclip_rerank.py',
           'geofusion/streetclip_ablation.py','hpc/run_streetclip_lora_rerank_35gb.sbatch',
           'tests/test_streetclip_lora_rerank.py','STREETCLIP_LORA_RERANK.md']
    expected={rel:digest(ROOT/rel) for rel in files}
    staging=ROOT/'tmp'/name
    staging.mkdir(parents=True,exist_ok=True)
    archive=staging/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in files:tar.add(ROOT/rel,arcname=rel,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_gradcam_20261113_135500'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
archive=Path({uploaded['path']!r})
expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,source,output,archive))
record=root/'logs'/({name!r}+'.submission.json')
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():
  print(record.read_text())
 else:
  if not source.exists():
   source.mkdir(parents=True)
   prior=json.loads((original/'snapshot_sha256.json').read_text())
   for folder in ('geobaseline','geofusion','artifacts'):
    for path in (original/folder).rglob('*'):
     if not path.is_file() or '__pycache__' in path.parts:continue
     relative=path.relative_to(original).as_posix()
     assert relative in prior and sha(path)==prior[relative],relative
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for relative,checksum in expected.items():assert sha(source/relative)==checksum,relative
  snapshot={{path.relative_to(source).as_posix():sha(path) for path in source.rglob('*') if path.is_file() and '__pycache__' not in path.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  batch=source/'hpc/run_streetclip_lora_rerank_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  python=root/'envs/foundation_v3/bin/python'
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_lora_rerank.py'],cwd=source,check=True)
  verify="""
from pathlib import Path
import json,torch
from geobaseline.io import load_prepared,file_sha256
from geofusion import streetclip_adapt
labels,rows,support,data=load_prepared('artifacts/visual_split')
assert len(rows)==49996 and len(labels)==124 and data['split_counts']=={{'train':34997,'val':7495,'test':7504}}
suite=Path({str('/datastore/binhvp/DinhThienPhuc/runs/streetclip_extensions_20261112_141508/adapt_selected')!r})
for seed in (406,407,408):
 path=suite/f'lora/seed_{{seed}}/best.pt'
 state=torch.load(path,map_location='cpu',weights_only=True)
 spec=state['spec']
 assert spec['source_sha256']==file_sha256(Path(streetclip_adapt.__file__))
 assert spec['manifest_sha256']==data['manifest_sha256'] and spec['size']==[672,294] and spec['seed']==seed
 assert spec['initial_head']['labels']==labels and spec['method']=='lora'
 assert json.loads((path.parent/'complete.json').read_text())['checkpoint_sha256']==file_sha256(path)
print('Three exact LoRA checkpoints and full visual-grouped split verified')
"""
  subprocess.run([str(python),'-c',verify],cwd=source,check=True)
  assert not output.exists(),'Choose a new isolated output directory'
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_LORA_RERANK_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phucdt_lora_rerank','--export',env,
           '--output='+log+'.out','--error='+log+'.err',str(batch)]
  subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  submitted=subprocess.run(command,capture_output=True,text=True,check=True)
  job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
  value={{'job_id':job,'source':str(source),'output':str(output),'seeds':[406,407,408],
          'gpu':'H200 MIG 2g.35gb','time_limit':'12:00:00',
          'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
          'comparison':'Exact LoRA672 global versus LoRA672 plus classwise rerank',
          'local_encoder':'Same adapted encoder per seed; 4 E2 crops at 336',
          'full_split':{{'train':34997,'val':7495,'test':7504}},
          'checks':'Unit tests, cache/head resume, fixed Top5, original-frame masking, checkpoint provenance, bash and Slurm preflight'}}
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\\n');temp.replace(record)
  print(json.dumps(value))
''',timeout=180)
    (ROOT/'artifacts'/f'{name}.deployment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
