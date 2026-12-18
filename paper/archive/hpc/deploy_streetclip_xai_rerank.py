"""Verify sources/tests and submit one isolated full-data XAI region study."""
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
    name = 'streetclip_xai_rerank_'+args.stamp
    files = ['geofusion/streetclip_xai_regions.py', 'geofusion/streetclip_xai_rerank.py',
             'hpc/run_streetclip_xai_rerank_35gb.sbatch', 'tests/test_streetclip_xai_regions.py',
             'tests/test_streetclip_gradcam.py', 'tests/test_streetclip_lora_rerank.py',
             'tests/test_foundation.py', 'STREETCLIP_XAI_RESEARCH.md']
    expected = {name: digest(ROOT/name) for name in files}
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
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  python=root/'envs/foundation_v3/bin/python'
  batch=source/'hpc/run_streetclip_xai_rerank_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  tests=subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_xai_regions.py',
   'tests/test_streetclip_gradcam.py','tests/test_streetclip_lora_rerank.py',
   'tests/test_foundation.py::test_logit_adjustment_sign_and_no_adjustment_at_inference'],
   cwd=source,capture_output=True,text=True)
  (source/'preflight_tests.txt').write_text(tests.stdout+'\\n'+tests.stderr)
  if tests.returncode:raise RuntimeError(tests.stdout+'\\n'+tests.stderr)
  verify="""
from pathlib import Path
from geobaseline.io import load_prepared
from geofusion.streetclip_xai_rerank import verify_sources
from geofusion.residual_cache import atomic_json
from geofusion.foundation_cache import RawImages
root=Path({REMOTE_ROOT!r})
labels,rows,support,data=load_prepared('artifacts/visual_split')
assert len(labels)==124 and len(rows)==49996 and data['split_counts']=={{'train':34997,'val':7495,'test':7504}}
for split in ('train','val','test'):
 RawImages(root/'data/compressed_dataset',[next(r for r in rows if r['split']==split)])[0]
proof=verify_sources(root/'runs/streetclip_lora_rerank_20261113_185850',
 root/'runs/streetclip_extensions_20261112_141508/adapt_selected',labels,rows,data)
atomic_json(Path('verified_real_inputs.json'),proof)
print('Three exact LoRA encoders, old rerankers, feature caches and test references verified')
"""
  checked=subprocess.run([str(python),'-c',verify],cwd=source,capture_output=True,text=True)
  (source/'preflight_inputs.txt').write_text(checked.stdout+'\\n'+checked.stderr)
  if checked.returncode:raise RuntimeError(checked.stdout+'\\n'+checked.stderr)
  assert shutil.disk_usage(root).free>15*1024**3,'Need 15 GiB free for new caches/checkpoints'
  assert not output.exists(),'Choose a separate output'
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_XAI_RERANK_OUTPUT={{output}}'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phucdt_xai_regions','--export',env,
   '--output='+log+'.out','--error='+log+'.err',str(batch)]
  preflight=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  (source/'slurm_preflight.txt').write_text(preflight.stdout+'\\n'+preflight.stderr)
  p=subprocess.run(command,capture_output=True,text=True,check=True)
  job=p.stdout.strip().split(';')[0];assert job.isdigit(),p.stdout
  value={{'job_id':job,'source':str(source),'output':str(output),'gpu':'H200 MIG 2g.35gb',
   'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
   'seeds':[406,407,408],'head_training_runs':24,'input_images_per_seed':49996,
   'time_limit':'2-00:00:00','cpus':8,'ram':'32G','reference_job':'23357',
   'reference_macro_f1_mean':0.6431823491865656,
   'methods':['Grad-CAM crop control','Finer-CAM Top5 crops','XAI-weighted dense pooling',
     'crop+dense feature fusion','matched random/uniform/extra-E2 controls'],
   'selection':'Validation epoch/lambda/branch; sealed before test. No true labels in region selection.',
   'full_split':{{'train':34997,'val':7495,'test':7504}},
   'checks':'Tiny real CLIP/LoRA gradients, forward invariance, fixed Top5, cache resume, real source hashes, bash/Slurm preflight',
   'test_summary':tests.stdout.strip(),'monitoring_requested':False}}
  temporary=record.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\\n');temporary.replace(record)
  print(json.dumps(value))
''', timeout=300)
    (ROOT/'artifacts'/f'{name}.deployment.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
