"""Verify an isolated LT-Soups experiment and queue it after CLAHE succeeds."""
import argparse
import ast
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,upload,remote_python


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',default=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S'))
    args=parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',args.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='lt_soups_geolocation_'+args.stamp
    dependencies=json.loads((ROOT/'artifacts/lt_soups_hpc_dependencies_20261201.json').read_text())
    subset=ROOT/'artifacts/lt_soups_geolocation_20261201/subsets'
    assert (subset/'complete.json').is_file(),'Finish the real train-only K-Means preparation first'
    paths=[*sorted((ROOT/'geofusion').glob('lt_soups_*.py')),
        ROOT/'configs/lt_soups_geolocation.json',ROOT/'tests/test_lt_soups.py',
        ROOT/'tests/test_geobench.py',ROOT/'tests/test_streetclip_lora_rerank.py',
        ROOT/'hpc/run_lt_soups_geolocation_35gb.sbatch',ROOT/'hpc/install_lt_soups_deps.py',
        ROOT/'analysis/prepare_lt_soups_subsets.py',ROOT/'analysis/audit_lt_soups_subsets.py',Path(__file__)]
    paths += [p for p in (ROOT/'artifacts/lt_soups_geolocation_20261201').rglob('*') if p.is_file()]
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True,exist_ok=True)
    archive=stage/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in paths:tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/{name}_{digest(archive)[:12]}.tar.gz')
    code=f'''
from pathlib import Path
import fcntl,hashlib,json,os,re,shutil,subprocess,tarfile,tempfile
from datetime import datetime,timezone
root=Path({REMOTE_ROOT!r}).resolve()
dependencies={dependencies!r}
dependency_path=Path(dependencies['path'])
assert dependency_path.resolve().is_relative_to(root)
assert json.loads((dependency_path/'complete.json').read_text())==dependencies
original=root/'projects/geoguessr_streetclip_clahe_recovery_20261201_112323'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
record=root/'logs'/({name!r}+'.submission.json')
archive=Path({uploaded['path']!r});expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,source,output,record,archive))
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def call(args):return subprocess.run(args,capture_output=True,text=True,check=True)
def clahe():
 text=call(['scontrol','show','job','234058']).stdout
 assert 'streetclip_clahe_recovery_20261201_112323' in text
 keys=('Command','WorkDir','StdOut','StdErr','TimeLimit','Nice','Dependency','ReqTRES')
 pairs=dict(re.findall(r'([A-Za-z][A-Za-z0-9_:/]*)=(.*?)(?=\\s+[A-Za-z][A-Za-z0-9_:/]*=|$)',text,re.S))
 return {{key:pairs[key].strip() for key in keys}}
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():print(record.read_text())
 else:
  protected=clahe()
  if not source.exists():
   source.mkdir()
   original_inventory=json.loads((original/'snapshot_sha256.json').read_text())
   for folder in ('geobaseline','geofusion','artifacts'):
    for path in (original/folder).rglob('*'):
     if not path.is_file() or '__pycache__' in path.parts:continue
     rel=path.relative_to(original).as_posix()
     assert sha(path)==original_inventory[rel],rel
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  python=root/'envs/foundation_v3/bin/python'
  batch=source/'hpc/run_lt_soups_geolocation_35gb.sbatch'
  call(['bash','-n',str(batch)])
  env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
           HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(source)+':'+str(dependency_path))
  tests=subprocess.run([str(python),'-m','pytest','-q','--tb=short','tests/test_lt_soups.py',
     'tests/test_geobench.py','tests/test_streetclip_lora_rerank.py'],cwd=source,env=env,
     capture_output=True,text=True)
  (source/'preflight_tests.txt').write_text(tests.stdout+'\\n'+tests.stderr)
  assert tests.returncode==0,tests.stdout+'\\n'+tests.stderr
  verify="""
from pathlib import Path
import json
from types import SimpleNamespace
import torch
from geofusion.lt_soups_suite import initialize
root=Path({REMOTE_ROOT!r});source=Path.cwd()
args=SimpleNamespace(root=root,config=source/'configs/lt_soups_geolocation.json',
 prepared=source/'artifacts/streetclip_visual_split_20261110',models_root=root/'models/foundation_v3',
 frozen_cache=root/'runs/streetclip_extensions_20261112_141508/resolution672/features',
 baseline=root/'runs/geobench_20261121_143145/ours',
 subsets=source/'artifacts/lt_soups_geolocation_20261201/subsets',output=Path({str(REMOTE_ROOT+'/runs/'+name)!r}))
config,prepared,native,subsets,plan=initialize(args,torch.device('cpu'))
assert config['seeds']==[406,407,408] and config['members_per_cap']==2
assert len(subsets['subsets'])==6 and all(s['classes']==124 for s in subsets['subsets'])
(source/'verified_real_inputs.json').write_text(json.dumps({{'plan':plan,'subsets':subsets}},indent=2)+chr(10))
print(json.dumps({{'verified':True,'subsets':len(subsets['subsets'])}}))
"""
  preflight=subprocess.run([str(python),'-c',verify],cwd=source,env=env,capture_output=True,text=True)
  assert preflight.returncode==0,preflight.stdout+'\\n'+preflight.stderr
  # Prove allocated filesystem capacity for both remaining CLAHE caches and
  # the three new float32 soup caches. Remove only this new private probe.
  probe=None;capacity=4*1024**3
  try:
   with tempfile.NamedTemporaryFile(prefix='ltsoups_capacity_',dir=root/'tmp',delete=False) as stream:
    probe=Path(stream.name);block=bytes(16*1024**2)
    for _ in range(capacity//len(block)):stream.write(block)
    stream.flush();os.fsync(stream.fileno())
    assert probe.stat().st_size==capacity
  finally:
   if probe is not None:
    assert probe.resolve().parent==root/'tmp' and probe.name.startswith('ltsoups_capacity_')
    probe.unlink(missing_ok=True)
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  log=str(root/'logs'/({name!r}+'_%j'))
  exported=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_LTSOUPS_OUTPUT={{output}},GEO_LTSOUPS_DEPS={{dependency_path}}'
  command=['sbatch','--parsable','--job-name=phuc_ltsoups','--nice=1000','--dependency=afterok:234058',
    '--comment='+{name!r},'--export',exported,'--output='+log+'.out','--error='+log+'.err',str(batch)]
  call(command[:1]+['--test-only']+command[1:])
  submitted=call(command);job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
  result={{'submitted_at_utc':datetime.now(timezone.utc).isoformat(),'job_id':job,'source':str(source),
   'output':str(output),'dependency_afterok':'234058','clahe_job_unchanged':clahe()==protected,
   'clahe_protected_fields':protected,'seeds':[406,407,408],'caps':[64,256,1024],
   'members_per_cap':2,'independent_finetunes':18,'gpu':'H200 MIG 2g.35gb',
   'cpus':4,'memory':'16G','time_limit':'2-23:00:00','nice':1000,
   'official_commit':'6c028fdf249783590c10abe9158975743b56d20b',
   'isolated_dependencies':dependencies,
   'source_snapshot_sha256':sha(source/'snapshot_sha256.json'),
   'verified_inputs_sha256':sha(source/'verified_real_inputs.json'),
   'tests_output':tests.stdout.strip(),'capacity_write_fsync_bytes':capacity,
   'other_users_jobs_modified':False,'baseline_source_modified':False,
   'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err'}}
  tmp=record.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\\n');tmp.replace(record)
  result['queue_at_submission']=call(['squeue','-h','-j',job,'-o','%i|%T|%M|%R']).stdout.strip()
  print(json.dumps(result))
'''
    compile(code,'deploy_remote.py','exec')
    for node in ast.walk(ast.parse(code)):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='verify' for t in node.targets):
            compile(ast.literal_eval(node.value),'real_input_preflight.py','exec')
    script=stage/'deploy_remote.py';script.write_text(code,encoding='utf-8',newline='\n')
    remote=upload(script,f'{REMOTE_ROOT}/tmp/{name}_deploy_{digest(script)[:12]}.py')
    result=remote_python('import runpy; runpy.run_path('+repr(remote['path'])+',run_name="__main__")',timeout=600)
    receipt=ROOT/'artifacts'/(name+'.deployment.json')
    receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'receipt':str(receipt),**result}),flush=True)


if __name__=='__main__':main()
