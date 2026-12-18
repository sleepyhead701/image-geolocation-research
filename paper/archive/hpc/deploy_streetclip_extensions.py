"""Verify an immutable snapshot, then submit four isolated MIG 35 GB jobs."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload
from deploy_streetclip_followup import PREPARED


CODE = ('geofusion/streetclip_extensions.py', 'geofusion/streetclip_adapt.py',
        'geofusion/streetclip_views.py', 'geofusion/foundation_backbones.py',
        'geofusion/foundation_cache.py', 'geofusion/foundation_train.py',
        'geofusion/prototype_suite.py', 'geofusion/prototype_xai.py',
        'hpc/run_streetclip_extensions_35gb.sbatch', 'tests/test_streetclip_extensions.py',
        'STREETCLIP_NEXT_EXPERIMENTS.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp):
        raise ValueError('Use stamp YYYYMMDD_HHMMSS')
    name = 'streetclip_extensions_' + args.stamp
    paths = {key: ROOT / key for key in CODE}
    paths.update({'artifacts/visual_split/' + key: ROOT / 'artifacts/streetclip_visual_split_20261110' / key
                  for key in PREPARED})
    expected = {key: digest(path) for key, path in paths.items()}
    staging = ROOT / 'tmp' / name
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / 'overlay.tar.gz'
    if archive.exists():
        with tarfile.open(archive) as tar:
            if {key: hashlib.sha256(tar.extractfile(key).read()).hexdigest() for key in paths} != expected:
                raise ValueError('Sources changed; choose a new deployment stamp')
    else:
        with tarfile.open(archive, 'w:gz') as tar:
            for key, path in paths.items():
                tar.add(path, arcname=key, recursive=False)
    uploaded = upload(archive, f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result = remote_python(f'''
from pathlib import Path
import fcntl,hashlib,json,shutil,subprocess,tarfile,tempfile
root=Path({REMOTE_ROOT!r}).resolve()
name={name!r}
original=root/'projects/geoguessr_foundation_v3_20261106_112149'
source=root/'projects'/('geoguessr_'+name)
suite=root/'runs'/name
baseline=root/'runs/streetclip_geometry_20261110_185627/geometry'
archive=Path({uploaded['path']!r})
expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,source,suite,baseline,archive))
def digest(path):
 with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
record=root/'logs'/(name+'.submission.json')
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not source.exists():
  temporary=Path(tempfile.mkdtemp(prefix=name+'.stage.',dir=source.parent))
  for rel,sha in json.loads((original/'snapshot_sha256.json').read_text()).items():
   if rel in expected or rel.split('/')[0] not in ('geobaseline','geofusion','artifacts'): continue
   src,dst=original/rel,temporary/rel
   assert src.resolve().is_relative_to(original) and dst.resolve().is_relative_to(temporary)
   assert digest(src)==sha,rel
   dst.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(src,dst)
  with tarfile.open(archive) as tar:
   members=tar.getmembers()
   assert set(m.name for m in members)==set(expected)
   assert all(m.isfile() and (temporary/m.name).resolve().is_relative_to(temporary) for m in members)
   tar.extractall(temporary,filter='data')
  temporary.rename(source)
 for rel,sha in expected.items(): assert digest(source/rel)==sha,rel
 batch=source/'hpc/run_streetclip_extensions_35gb.sbatch'
 python=root/'envs/foundation_v3/bin/python'
 subprocess.run(['bash','-n',str(batch)],check=True)
 subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_extensions.py'],cwd=source,check=True)
 subprocess.run([str(python),'-c',
  'from pathlib import Path;from geobaseline.io import load_prepared;'
  'from geofusion.prototype_suite import verify_cache;from geofusion.streetclip_extensions import load_probe;'
  'import torch;labels,rows,support,data=load_prepared("artifacts/visual_split");'
  'cache=Path('+repr(str(baseline/'features/rectangular'))+');'
  'meta=verify_cache(cache,"streetclip",data["manifest_sha256"]);'
  'assert len(rows)==49996 and len(labels)==124 and meta["images"]==len(rows);'
  'assert meta["spec"]["view"]["canvas_width_height"]==[504,224];'
  '[load_probe(Path('+repr(str(baseline/'rectangular_la'))+')/f"seed_{{s}}",meta,labels,data["manifest_sha256"],s,torch.device("cpu")) for s in (406,407,408)]'],
  cwd=source,check=True)
 values=json.loads(record.read_text()) if record.exists() else {{}}
 stages=[('classifier504','01:00:00',4),('resolution672','06:00:00',8),
         ('adapt504','24:00:00',8),('adapt_selected','36:00:00',8)]
 for stage,limit,cpus in stages:
  if stage in values: continue
  assert not (suite/stage).exists()
  env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_SUITE_DIR={{suite}},GEO_BASELINE_DIR={{baseline}}'
  options=[]
  if stage=='adapt_selected':
   dependency='afterok:'+':'.join(values[s]['job_id'] for s in ('classifier504','resolution672'))
   options=['--dependency='+dependency,'--kill-on-invalid-dep=yes']
  log=f'{{root}}/logs/{{name}}_{{stage}}_%j'
  p=subprocess.run(['sbatch','--parsable','--job-name=phucdt_'+stage,'--time='+limit,
                    '--cpus-per-task='+str(cpus),'--chdir='+str(root),'--output='+log+'.out',
                    '--error='+log+'.err','--export',env,*options,str(batch),stage],
                   capture_output=True,text=True,check=True)
  job=p.stdout.strip().split(';')[0]
  assert job.isdigit(),p.stdout
  values[stage]={{'job_id':job,'output':str(suite/stage),'log':log.replace('%j',job)+'.out',
                 'dependency':options[0] if options else None,'time_limit':limit}}
  temp=record.with_suffix('.tmp'); temp.write_text(json.dumps(values,indent=2)+'\\n');temp.replace(record)
 print(json.dumps({{'source':str(source),'suite':str(suite),'jobs':values,
                   'manifest_sha256':expected['artifacts/visual_split/manifest.csv']}}))
''', timeout=180)
    (ROOT / 'artifacts/streetclip_extensions_deployment.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
