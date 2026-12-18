"""Create an isolated snapshot and submit a small MIG35 LoRA XAI export."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use YYYYMMDD_HHMMSS')
    name = 'streetclip_lora_xai_' + args.stamp
    files = ['geofusion/streetclip_lora_xai.py', 'hpc/run_streetclip_lora_xai_35gb.sbatch',
             'tests/test_streetclip_lora_xai.py']
    inventory = {rel: digest(ROOT/rel) for rel in files}
    staging = ROOT/'tmp'/name
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging/'overlay.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for rel in files:
            tar.add(ROOT/rel, arcname=rel, recursive=False)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    value = remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_extensions_20261112_141508'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
archive=Path({uploaded['path']!r})
expected={inventory!r}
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
   for folder in ('geobaseline','geofusion','artifacts'):
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  batch=source/'hpc/run_streetclip_lora_xai_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  python=root/'envs/foundation_v3/bin/python'
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_lora_xai.py'],cwd=source,check=True)
  assert not output.exists(),'Use a new output directory'
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_XAI_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phucdt_lora_xai','--export',env,
           '--output='+log+'.out','--error='+log+'.err',str(batch)]
  preflight=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  submitted=subprocess.run(command,capture_output=True,text=True,check=True)
  job=submitted.stdout.strip().split(';')[0]
  assert job.isdigit(),submitted.stdout
  result={{'job_id':job,'source':str(source),'output':str(output),
           'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
           'gpu':'NVIDIA H200 MIG 2g.35gb','time_limit':'00:30:00',
           'method':'Occlusion on LoRA 672 compared with frozen 672, validation-selected seed',
           'checks':'Unit tests, bash syntax and Slurm resource preflight passed'}}
  temporary=record.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\\n');temporary.replace(record)
  print(json.dumps(result))
''', timeout=180)
    (ROOT/'artifacts'/f'{name}.deployment.json').write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(value), flush=True)


if __name__ == '__main__':
    main()
