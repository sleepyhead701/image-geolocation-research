"""Deploy the masked Qwen test on job 10680's split and submit to Slurm."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


FILES = ('geobaseline/vlm_benchmark.py', 'geobaseline/vlm_protocol.py', 'geobaseline/qwen_matched.py',
         'configs/qwen_hpc_test_masked.json', 'hpc/run_qwen_matched_35gb.sbatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use stamp YYYYMMDD_HHMMSS')
    name = 'qwen_matched_' + args.stamp
    stage = ROOT / 'tmp' / name
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / 'overlay.tar.gz'
    expected = {file: digest(ROOT / file) for file in FILES}
    if archive.exists():
        with tarfile.open(archive) as tar:
            if {file: hashlib.sha256(tar.extractfile(file).read()).hexdigest() for file in FILES} != expected:
                raise ValueError('Source changed. Use a new stamp.')
    else:
        temp = archive.with_suffix('.tmp')
        with tarfile.open(temp, 'w:gz') as tar:
            for file in FILES:
                tar.add(ROOT / file, arcname=file, recursive=False)
        temp.replace(archive)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')

    result = remote_python(f'''
from pathlib import Path
import fcntl, hashlib, json, os, shutil, subprocess, tarfile, tempfile

root = Path({REMOTE_ROOT!r}).resolve()
name = {name!r}
source = root/'projects'/('geoguessr_'+name)
output = root/'runs'/name
archive = Path({uploaded['path']!r})
assert all(p.resolve().is_relative_to(root) for p in (source,output,archive))
original = root/'projects/geoguessr_foundation_v3_20261106_112149'
expected = {expected!r}

def digest(path):
 with path.open('rb') as f:
  return hashlib.file_digest(f,'sha256').hexdigest()

with (root/'logs/qwen_matched_environment.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 env = root/'envs/qwen_matched'
 python = env/'bin/python'
 ready = env/'ready.json'
 versions = {{'transformers':'4.57.6','accelerate':'1.12.0','psutil':'7.1.3'}}
 if not ready.is_file():
  if not python.is_file():
   subprocess.run(['python3','-m','venv',str(env)],check=True)
  site = env/'lib/python3.12/site-packages'
  inherited = [root/f'envs/{{name}}/lib/python3.12/site-packages' for name in ('foundation_v3','fusion')]
  assert all(p.is_dir() for p in inherited)
  (site/'hpc_readonly_dependencies.pth').write_text('\\n'.join(map(str,inherited))+'\\n')
  subprocess.run([str(python),'-m','pip','install','--disable-pip-version-check','--ignore-installed','--no-deps',
                  *[f'{{k}}=={{v}}' for k,v in versions.items()]],check=True,stdout=subprocess.DEVNULL)
 else:
  assert json.loads(ready.read_text())==versions
 subprocess.run([str(python),'-c','import torch,accelerate; from transformers import Qwen3VLForConditionalGeneration, AutoProcessor'],check=True)
 ready.write_text(json.dumps(versions))

record = root/'logs'/(name+'.submission.json')
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not source.exists():
  stage = Path(tempfile.mkdtemp(prefix=name+'.stage.',dir=source.parent))
  inventory = json.loads((original/'snapshot_sha256.json').read_text())
  for rel, checksum in inventory.items():
   if rel in expected or rel.split('/')[0] not in ('geobaseline','artifacts'):
    continue
   src, dst = original/rel, stage/rel
   assert src.resolve().is_relative_to(original) and dst.resolve().is_relative_to(stage)
   assert digest(src)==checksum, rel
   dst.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(src,dst)
  with tarfile.open(archive) as tar:
   members=tar.getmembers()
   assert set(m.name for m in members)==set(expected)
   assert all(m.isfile() and (stage/m.name).resolve().is_relative_to(stage) for m in members)
   tar.extractall(stage,filter='data')
  stage.rename(source)
 for rel,checksum in expected.items():
  assert digest(source/rel)==checksum,rel
 batch=source/'hpc/run_qwen_matched_35gb.sbatch'
 subprocess.run(['bash','-n',str(batch)],check=True)
 # Validate the exact split and both original StreetCLIP references on CPU.
 subprocess.run([str(python),'-c',
  'from pathlib import Path;from geobaseline.qwen_matched import streetclip_references,MANIFEST,SAMPLES,LABELS,EVALUATED_LABELS;'
  'from geobaseline.io import load_prepared;'
  'labels,rows,_,summary=load_prepared(Path("artifacts/baseline124"));'
  'test=[r for r in rows if r["split"]=="test"];'
  'assert (len(test),len(labels),len({{r["label"] for r in test}}),summary["manifest_sha256"])==(SAMPLES,LABELS,EVALUATED_LABELS,MANIFEST);'
  'streetclip_references(Path("/datastore/binhvp/phucdt/runs/foundation_v3_20261106_112149"))'],cwd=source,check=True)
 if record.exists():
  value=json.loads(record.read_text())
 else:
  assert not output.exists(), 'Output already exists before submission'
  exports={{'GEO_CODE_DIR':str(source),'GEO_SUITE_DIR':str(output)}}
  prefetch_log=root/'logs'/(name+'.prefetch.log')
  with prefetch_log.open('ab') as log:
   subprocess.Popen(['bash',str(batch),'prefetch'],cwd=root,env=os.environ | exports,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  env_spec='ALL,'+','.join(f'{{k}}={{v}}' for k,v in exports.items())
  r=subprocess.run(['sbatch','--parsable','--export',env_spec,str(batch)],capture_output=True,text=True,check=True)
  job=r.stdout.strip().split(';')[0]
  assert job.isdigit(),r.stdout
  value={{'job_id':job,'source':str(source),'suite':str(output),'reference_job':'10680',
          'log_out':str(root/f'logs/qwen_matched_{{job}}.out'),'log_err':str(root/f'logs/qwen_matched_{{job}}.err'),
          'prefetch_log':str(prefetch_log),'comparison':str(output/'comparison.csv')}}
  temp=record.with_suffix('.tmp')
  temp.write_text(json.dumps(value,indent=2)+'\\n')
  temp.replace(record)
 status=subprocess.run(['squeue','-h','-j',value['job_id'],'-o','%i|%T|%R'],capture_output=True,text=True)
 value['queue']=status.stdout.strip()
 print(json.dumps(value))
''', timeout=200)
    (ROOT / 'artifacts/qwen_matched_deployment.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
