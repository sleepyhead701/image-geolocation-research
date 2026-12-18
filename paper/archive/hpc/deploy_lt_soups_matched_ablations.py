"""Validate and submit two matched controls, serialized on one MIG allocation."""
import ast
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,upload,remote_python


def main():
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    name='lt_soups_matched_ablations_'+stamp
    paths=[ROOT/p for p in ('geofusion/lt_soups_ablations.py','configs/lt_soups_random_tau05.json',
        'configs/lt_soups_full_train_ema_tau05.json','configs/lt_soups_classifier_tau05.json',
        'configs/lt_soups_geolocation.json','tests/test_lt_soups_ablations.py','tests/test_lt_soups.py',
        'hpc/run_lt_soups_matched_ablation_35gb.sbatch')]
    paths.append(Path(__file__).resolve())
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True,exist_ok=False)
    archive=stage/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in paths:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    uploaded=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
    code=f'''
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,tarfile,tempfile
from datetime import datetime,timezone
root=Path({REMOTE_ROOT!r}).resolve()
name={name!r};stamp={stamp!r}
original=root/'projects/geoguessr_lt_soups_tau05_reranker_20261203_155325'
random_source=root/'projects/geoguessr_lt_soups_geolocation_20261201_171212'
source=root/'projects'/('geoguessr_'+name)
record=root/'logs'/(name+'.submission.json')
archive=Path({uploaded['path']!r});expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,random_source,source,record,archive))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def call(args,**kwargs):
 p=subprocess.run(args,capture_output=True,text=True,**kwargs)
 if p.returncode:raise RuntimeError(p.stdout+'\\n'+p.stderr)
 return p
def persist(value):
 temporary=record.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\\n');temporary.replace(record)
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():status=json.loads(record.read_text())
 else:
  assert not source.exists(),'Use the same uploaded script/record to resume deployment'
  source.mkdir()
  inventory=json.loads((original/'snapshot_sha256.json').read_text())
  for folder in ('geofusion','geobaseline','artifacts/streetclip_visual_split_20261110'):
   for p in (original/folder).rglob('*'):
    if not p.is_file() or '__pycache__' in p.parts:continue
    assert sha(p)==inventory[p.relative_to(original).as_posix()],str(p)
   shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  random_dir=random_source/'artifacts/lt_soups_geolocation_20261201/random_control_subsets'
  random_inventory=json.loads((random_source/'snapshot_sha256.json').read_text())
  for p in random_dir.rglob('*'):
   if p.is_file():assert sha(p)==random_inventory[p.relative_to(random_source).as_posix()],str(p)
  shutil.copytree(random_dir,source/'artifacts/matched_ablation_random_subsets')
  with tarfile.open(archive) as tar:
   members=tar.getmembers();assert {{m.name for m in members}}==set(expected)
   assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in members)
   tar.extractall(source,filter='data')
  for relative,checksum in expected.items():assert sha(source/relative)==checksum,relative
  python=root/'envs/foundation_v3/bin/python';batch=source/'hpc/run_lt_soups_matched_ablation_35gb.sbatch'
  call(['bash','-n',str(batch)])
  env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),
           CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
           OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLBACKEND='Agg')
  tests=call([str(python),'-m','pytest','-q','--tb=short','tests/test_lt_soups.py','tests/test_lt_soups_ablations.py'],cwd=source,env=env)
  (source/'preflight_tests.txt').write_text(tests.stdout+'\\n'+tests.stderr)
  verify="""
from pathlib import Path
from types import SimpleNamespace
import json
from geofusion.lt_soups_ablations import initialize
root=Path({REMOTE_ROOT!r});source=Path.cwd();results={{}}
for kind,config,subsets in [('full_train','lt_soups_full_train_ema_tau05.json','matched_ablation_full_subsets'),
                            ('random','lt_soups_random_tau05.json','matched_ablation_random_subsets')]:
 args=SimpleNamespace(kind=kind,root=root,prepared=source/'artifacts/streetclip_visual_split_20261110',
  models_root=root/'models/foundation_v3',
  frozen_cache=root/'runs/streetclip_extensions_20261112_141508/resolution672/features',
  baseline=root/'runs/geobench_20261121_143145/ours',subsets=source/'artifacts'/subsets,
  config=source/'configs'/config,reference_config=source/'configs/lt_soups_classifier_tau05.json',
  reference_run=root/'runs/lt_soups_tau05_reranker_20261203_155325',
  output=root/'runs'/({name!r}+'_'+kind))
 c,prepared,native,s,plan=initialize(args)
 results[kind]={{'subsets':s['subsets'],'config':c,'runtime':plan['runtime'],
                'protected_inventory_sha256':plan['protected_inventory_sha256']}}
print(json.dumps(results))
"""
  check=call([str(python),'-c',verify],cwd=source,env=env)
  # initialize() also prints subset progress; its final line is the result.
  checked=json.loads(check.stdout.strip().splitlines()[-1])
  (source/'verified_inputs.json').write_text(json.dumps(checked,indent=2)+'\\n')
  probe=None;capacity=6*1024**3
  try:
   with tempfile.NamedTemporaryFile(prefix='matched_ablation_capacity_',dir=root/'tmp',delete=False) as stream:
    probe=Path(stream.name);block=bytes(16*1024**2)
    for _ in range(capacity//len(block)):stream.write(block)
    stream.flush();os.fsync(stream.fileno())
   assert probe.stat().st_size==capacity
  finally:
   if probe is not None:
    assert probe.resolve().parent==root/'tmp' and probe.name.startswith('matched_ablation_capacity_')
    probe.unlink(missing_ok=True)
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  status={{'stamp':stamp,'source':str(source),'prepared':True,'jobs':[],
           'seeds':[406,407,408],'reference_job_id':'254421','gpu_policy':'One MIG at a time; random afterany full_train',
           'preflight_tests':tests.stdout.strip(),'capacity_write_fsync_bytes':capacity,
           'source_snapshot_sha256':sha(source/'snapshot_sha256.json'),
           'verified_inputs_sha256':sha(source/'verified_inputs.json'),
           'old_artifacts_modified':False,'other_jobs_modified':False}}
  persist(status)
 for kind in ('full_train','random'):
  if any(j['kind']==kind for j in status['jobs']):continue
  output=root/'runs'/(name+'_'+kind)
  log=str(root/'logs'/(name+'_'+kind+'_%j'))
  exported=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_ABLATION_KIND={{kind}},GEO_ABLATION_OUTPUT={{output}}'
  time_limit='1-00:00:00' if kind=='full_train' else '2-23:00:00'
  command=['sbatch','--parsable','--job-name=phuc_lt_'+kind,'--nice=1000','--time='+time_limit,
    '--comment='+name+'_'+kind,'--export',exported,'--output='+log+'.out','--error='+log+'.err',
    str(source/'hpc/run_lt_soups_matched_ablation_35gb.sbatch')]
  dependency=None
  if kind=='random':
   dependency=next(j['job_id'] for j in status['jobs'] if j['kind']=='full_train')
   command.insert(1,'--dependency=afterany:'+dependency)
  call(command[:1]+['--test-only']+command[1:])
  submitted=call(command);job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
  status['jobs'].append({{'kind':kind,'job_id':job,'source':str(source),'output':str(output),
    'submitted_at_utc':datetime.now(timezone.utc).isoformat(),'time_limit':time_limit,
    'dependency_afterany':dependency,'seeds':[406,407,408],
    'independent_finetunes':3 if kind=='full_train' else 18,'gpu':'H200 MIG 2g.35gb',
    'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err'}})
  persist(status)
 for item in status['jobs']:
  item['queue']=call(['squeue','-h','-j',item['job_id'],'-o','%i|%T|%M|%R']).stdout.strip()
 print(json.dumps(status))
'''
    compile(code,'deploy_ablations_remote.py','exec')
    for node in ast.walk(ast.parse(code)):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='verify' for t in node.targets):
            compile(ast.literal_eval(node.value),'real_input_preflight.py','exec')
    script=stage/'deploy_remote.py';script.write_text(code,encoding='utf-8',newline='\n')
    remote=upload(script,REMOTE_ROOT+'/tmp/'+name+'_deploy.py')
    result=remote_python('import runpy; runpy.run_path('+repr(remote['path'])+',run_name="__main__")',timeout=900)
    path=ROOT/'artifacts'/(name+'.deployment.json');path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'receipt':str(path),**result}),flush=True)


if __name__=='__main__':main()
