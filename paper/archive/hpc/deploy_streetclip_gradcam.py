"""Submit a separate Grad-CAM job after the paired occlusion export succeeds."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use YYYYMMDD_HHMMSS')
    name = 'streetclip_gradcam_' + args.stamp
    files = ['geofusion/streetclip_gradcam.py', 'hpc/run_streetclip_gradcam_35gb.sbatch',
             'tests/test_streetclip_gradcam.py', 'GRADCAM_STREETCLIP.md']
    expected = {rel: digest(ROOT/rel) for rel in files}
    temporary = ROOT/'tmp'/name
    temporary.mkdir(parents=True, exist_ok=True)
    archive = temporary/'overlay.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for rel in files:
            tar.add(ROOT/rel, arcname=rel, recursive=False)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result = remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_lora_xai_20261113_085857'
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
   inventory=json.loads((original/'snapshot_sha256.json').read_text())
   for folder in ('geobaseline','geofusion','artifacts'):
    for src in (original/folder).rglob('*'):
     if not src.is_file() or '__pycache__' in src.parts:continue
     rel=src.relative_to(original).as_posix()
     assert rel in inventory and sha(src)==inventory[rel],rel
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  batch=source/'hpc/run_streetclip_gradcam_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  python=root/'envs/foundation_v3/bin/python'
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_gradcam.py'],cwd=source,check=True)
  assert not output.exists(),'Use a new output directory'
  occlusion=root/'runs/streetclip_lora_xai_20261113_085857'
  finished=(occlusion/'complete.json').exists()
  if finished:
   prior=json.loads((occlusion/'complete.json').read_text())
   assert prior['prediction_reproduction_passed'] and prior['cases']>=12
  dependency=[] if finished else ['--dependency=afterok:16968','--kill-on-invalid-dep=yes']
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_GRADCAM_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phucdt_gradcam','--export',env,
           *dependency,
           '--output='+log+'.out','--error='+log+'.err',str(batch)]
  subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  p=subprocess.run(command,capture_output=True,text=True,check=True)
  job=p.stdout.strip().split(';')[0]
  assert job.isdigit(),p.stdout
  value={{'job_id':job,'dependency':'afterok:16968' if dependency else None,'source':str(source),'output':str(output),
          'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
          'gpu':'H200 MIG 2g.35gb','time_limit':'00:30:00',
          'methods':['Grad-CAM class logit','Grad-CAM contrastive margin','paired occlusion'],
          'checks':'CPU gradient tests on a real tiny CLIP ViT, rectangular mapping, bash and Slurm preflight'}}
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\\n');temp.replace(record)
  print(json.dumps(value))
''', timeout=180)
    record = ROOT/'artifacts'/f'{name}.deployment.json'
    record.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
