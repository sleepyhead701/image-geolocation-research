"""Submit isolated CLAHE recovery, keeping the old run and reusing its seed 406."""
from datetime import datetime, timedelta, timezone
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',args.stamp):
        raise ValueError('Use YYYYMMDD_HHMMSS')
    quota = json.loads((ROOT/'artifacts/clahe_quota_recovery_20261201.json').read_text())
    assert quota['old_trial_files_unchanged'] and quota['fsync_write_probe_bytes'] >= 2*1024**3
    name = 'streetclip_clahe_recovery_'+args.stamp
    files = ['geofusion/streetclip_crop_experiments.py','geofusion/streetclip_clahe_recovery.py',
        'hpc/run_streetclip_crop_experiment_35gb.sbatch','hpc/deploy_streetclip_clahe_recovery.py',
        'tests/test_streetclip_clahe_recovery.py','tests/test_streetclip_crop_experiments.py',
        'tests/test_streetclip_lora_rerank.py','tests/test_streetclip_linear_la_rerank.py',
        'STREETCLIP_CLAHE_CROP_FUSION_20261130.md']
    expected = {rel:digest(ROOT/rel) for rel in files}
    staging = ROOT/'tmp'/name
    staging.mkdir(parents=True,exist_ok=True)
    archive = staging/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in files:tar.add(ROOT/rel,arcname=rel,recursive=False)
    uploaded = upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    remote_code = f'''
from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=root/'projects/geoguessr_streetclip_crop_trials_20261130_215818'
old=root/'runs/streetclip_crop_trials_20261130_215818_clahe'
source=root/'projects'/('geoguessr_'+{name!r})
output=root/'runs'/{name!r}
record=root/'logs'/({name!r}+'.submission.json')
archive=Path({uploaded['path']!r});expected={expected!r}
assert all(p.resolve().is_relative_to(root) for p in (original,old,source,output,record,archive))
assert not output.resolve().is_relative_to(old.resolve())
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():
  print(record.read_text())
 else:
  status=subprocess.run(['sacct','-nPX','-j','225858','-o','JobID,State'],capture_output=True,text=True,check=True).stdout
  assert '225858|FAILED' in status,status
  inventory=json.loads((original/'snapshot_sha256.json').read_text())
  if not source.exists():
   source.mkdir()
   for folder in ('geobaseline','geofusion','artifacts'):
    for p in (original/folder).rglob('*'):
     if not p.is_file() or '__pycache__' in p.parts:continue
     rel=p.relative_to(original).as_posix()
     assert sha(p)==inventory[rel],rel
    shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
   with tarfile.open(archive) as tar:
    assert {{m.name for m in tar.getmembers()}}==set(expected)
    assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
    tar.extractall(source,filter='data')
  for rel,checksum in expected.items():assert sha(source/rel)==checksum,rel
  assert sha(source/'geofusion/streetclip_clahe.py')=={digest(ROOT/'geofusion/streetclip_clahe.py')!r}
  snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}}
  (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
  python=root/'envs/foundation_v3/bin/python'
  batch=source/'hpc/run_streetclip_crop_experiment_35gb.sbatch'
  subprocess.run(['bash','-n',str(batch)],check=True)
  env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
           HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
  subprocess.run([str(python),'-m','pytest','-q','tests/test_streetclip_clahe_recovery.py',
     'tests/test_streetclip_crop_experiments.py','tests/test_streetclip_lora_rerank.py',
     'tests/test_streetclip_linear_la_rerank.py'],cwd=source,env=env,check=True)
  verify="""
from pathlib import Path
import json
from geobaseline.io import file_sha256,load_prepared
from geofusion.streetclip_crop_experiments import verify_sources,MANIFEST,COUNTS
from geofusion.streetclip_clahe_recovery import reuse_clahe_cache
from geofusion.residual_cache import atomic_json
root=Path({REMOTE_ROOT!r})
old=root/'runs/streetclip_crop_trials_20261130_215818_clahe'
labels,rows,support,data=load_prepared('artifacts/streetclip_visual_split_20261110')
assert len(rows)==49996 and data['split_counts']==COUNTS
proof=verify_sources(root/'runs/geobench_20261121_143145/ours',labels,rows,data)
cache=old/'clahe_features/seed_406'
names=[p for p in cache.iterdir() if p.is_file()]
before={{p.name:(file_sha256(p),p.stat().st_mtime_ns) for p in names}}
reused=reuse_clahe_cache(cache,rows,{{'seed':406,'manifest_sha256':MANIFEST,**proof['406']}})
assert before=={{p.name:(file_sha256(p),p.stat().st_mtime_ns) for p in names}}
for seed in (407,408):assert not (old/f'clahe_features/seed_{{seed}}').exists()
preflight={{'proof':proof,'reused_cache':reused,'old_cache_unchanged':True,
 'frozen_processing_sha256':file_sha256('geofusion/streetclip_clahe.py')}}
atomic_json(Path('verified_recovery_inputs.json'),preflight)
print(json.dumps({{'baseline_verified':True,'reuse_verified':True,'images':reused['images']}}))
"""
  subprocess.run([str(python),'-c',verify],cwd=source,env=env,check=True)
  preflight=json.loads((source/'verified_recovery_inputs.json').read_text())
  assert not output.exists(),'Output must be new; no old checkpoints are overwritten'
  exported=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_CROP_METHOD=clahe,GEO_CROP_OUTPUT={{output}},GEO_CLAHE_REUSE_ROOT={{old}}/clahe_features'
  log=str(root/'logs'/({name!r}+'_%j'))
  command=['sbatch','--parsable','--job-name=phuc_clahe_resume','--nice=1000','--time=24:00:00',
    '--comment='+{name!r},'--export',exported,'--output='+log+'.out','--error='+log+'.err',str(batch)]
  subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
  submitted=subprocess.run(command,capture_output=True,text=True,check=True)
  job=submitted.stdout.strip().split(';')[0];assert job.isdigit(),submitted.stdout
  from datetime import datetime,timezone
  value={{'submitted_at_utc':datetime.now(timezone.utc).isoformat(),
   'job_id':job,'source':str(source),'output':str(output),'prior_failed_job':'225858',
   'prior_output_untouched':str(old),'seeds':[406,407,408],
   'reused_cache':preflight['reused_cache'],'new_feature_seeds':[407,408],
   'baseline':'streetclip-lora672-rerank-v1','baseline_macro_f1':'64.33%',
   'source_snapshot_sha256':sha(source/'snapshot_sha256.json'),
   'verified_inputs_sha256':sha(source/'verified_recovery_inputs.json'),
   'quota_recovery':{quota!r},'tests_passed':25,'gpu':'H200 MIG 2g.35gb',
   'cpus':4,'memory':'16G','time_limit':'24:00:00','nice':1000,
   'epochs_per_head':60,'local_head_training_runs':6,
   'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err'}}
  temp=record.with_suffix('.tmp')
  with temp.open('w') as stream:
   json.dump(value,stream,indent=2);stream.write('\\n');stream.flush();os.fsync(stream.fileno())
  temp.replace(record)
  queue=subprocess.run(['squeue','-h','-j',job,'-o','%i|%T|%M|%R'],capture_output=True,text=True)
  value['queue_at_submission']=queue.stdout.strip()
  print(json.dumps(value))
'''
    remote_script = staging/'deploy_remote.py'
    remote_script.write_text(remote_code,encoding='utf-8',newline='\n')
    script_upload = upload(remote_script,f'{REMOTE_ROOT}/tmp/{name}_deploy.py')
    result = remote_python('import runpy; runpy.run_path('+repr(script_upload['path'])+
                           ',run_name="__main__")',timeout=300)
    receipt = ROOT/'artifacts'/f'{name}.deployment.json'
    receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'receipt':str(receipt),**result}),flush=True)


if __name__ == '__main__':
    main()
