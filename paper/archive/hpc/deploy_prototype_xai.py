"""Deploy the prototype experiment on top of job 10680's source snapshot."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


FILES = ('geofusion/prototype_suite.py', 'geofusion/prototype_xai.py', 'hpc/train_prototype_xai_35gb.sbatch')
FOUNDATION_SNAPSHOT = 'geoguessr_foundation_v3_20261106_112149'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use stamp YYYYMMDD_HHMMSS')
    name = 'prototype_xai_' + args.stamp
    source = f'{REMOTE_ROOT}/projects/geoguessr_{name}'
    output = f'{REMOTE_ROOT}/runs/{name}'
    local_stage = ROOT / 'tmp' / name
    local_stage.mkdir(parents=True, exist_ok=True)
    archive = local_stage / 'overlay.tar.gz'
    checksums = {file: digest(ROOT / file) for file in FILES}
    if archive.exists():
        with tarfile.open(archive) as tar:
            archived = {file: hashlib.sha256(tar.extractfile(file).read()).hexdigest() for file in FILES}
        if archived != checksums:
            raise ValueError('The source changed. Use a new stamp for deployment.')
    else:
        temporary = archive.with_suffix('.tmp')
        with tarfile.open(temporary, 'w:gz') as tar:
            for file in FILES:
                tar.add(ROOT / file, arcname=file, recursive=False)
        temporary.replace(archive)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    print(json.dumps({'stage': 'preparing_snapshot', 'source': source}), flush=True)

    info = remote_python(f'''
from pathlib import Path
import fcntl, hashlib, json, shutil, subprocess, tarfile, tempfile
root = Path({REMOTE_ROOT!r}).resolve()
original = root / 'projects' / {FOUNDATION_SNAPSHOT!r}
target = Path({source!r})
output = Path({output!r})
archive = Path({uploaded['path']!r})
expected = {checksums!r}
assert all(p.resolve().is_relative_to(root) for p in (original,target,output,archive))
foundation = root / 'runs/foundation_v3_20261106_112149'
assert json.loads((foundation/'complete.json').read_text())['stage']=='complete'
for model in ('streetclip','siglip2','dinov2'):
 assert (foundation/model/'features/complete.json').is_file()
 for seed in (406,407,408):
  assert (foundation/model/'cosine_la_tau05'/f'seed_{{seed}}'/'best.pt').is_file()

def digest(path):
 with path.open('rb') as handle:
  return hashlib.file_digest(handle,'sha256').hexdigest()

record = root / 'logs' / {name + '.submission.json'!r}
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not target.exists():
  stage = Path(tempfile.mkdtemp(prefix=target.name+'.stage.',dir=target.parent))
  original_inventory = json.loads((original/'snapshot_sha256.json').read_text())
  for relative,checksum in original_inventory.items():
   if relative.split('/')[0] not in ('geobaseline','geofusion','artifacts'):
    continue
   src = original/relative
   dst = stage/relative
   assert src.resolve().is_relative_to(original) and dst.resolve().is_relative_to(stage)
   assert digest(src)==checksum, relative
   dst.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(src,dst)
  with tarfile.open(archive) as tar:
   members = tar.getmembers()
   assert set(m.name for m in members)==set(expected)
   assert all(m.isfile() and (stage/m.name).resolve().is_relative_to(stage) for m in members)
   tar.extractall(stage,filter='data')
  for relative,checksum in expected.items():
   assert digest(stage/relative)==checksum, relative
  stage.rename(target)
 for relative,checksum in expected.items():
  assert digest(target/relative)==checksum, relative
 batch = target/'hpc/train_prototype_xai_35gb.sbatch'
 subprocess.run(['bash','-n',str(batch)],check=True)
 python = root/'envs/foundation_v3/bin/python'
 subprocess.run([str(python),'-m','geofusion.prototype_suite','--help'],cwd=target,
                stdout=subprocess.DEVNULL,check=True)
 if record.exists():
  value = json.loads(record.read_text())
 else:
  assert not output.exists(), 'Output already exists before submission'
  env = f'ALL,GEO_CODE_DIR={{target}},GEO_SUITE_DIR={{output}}'
  r = subprocess.run(['sbatch','--parsable','--export',env,str(batch)],capture_output=True,text=True,check=True)
  job = r.stdout.strip().split(';')[0]
  assert job.isdigit(), r.stdout
  value = {{'job_id':job,'source':str(target),'suite':str(output),'foundation_job_id':'10680',
            'log_out':str(root/f'logs/prototype_xai_{{job}}.out'),
            'log_err':str(root/f'logs/prototype_xai_{{job}}.err'),'overlay_sha256':expected}}
  temp = record.with_suffix('.tmp')
  temp.write_text(json.dumps(value,indent=2)+'\\n')
  temp.replace(record)
 status = subprocess.run(['squeue','-h','-j',value['job_id'],'-o','%i|%T|%R'],
                         capture_output=True,text=True)
 value['queue'] = status.stdout.strip()
 print(json.dumps(value))
''', timeout=120)
    record = ROOT / 'artifacts' / 'prototype_xai_deployment.json'
    record.write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
