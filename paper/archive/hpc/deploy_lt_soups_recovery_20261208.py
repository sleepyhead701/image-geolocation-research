"""Repair and resubmit only failed LT full-train, without automatic successors."""
from datetime import datetime
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    receipt = ROOT / 'artifacts/lt_soups_recovery_20261208.deployment.json'
    if receipt.exists():
        print(receipt.read_text())
        return
    prior = remote_python(f"from pathlib import Path;import json;p=Path({REMOTE_ROOT!r})/'logs/lt_soups_recovery_20261208.submission.json';print(json.dumps(json.loads(p.read_text()) if p.exists() else {{}}))")
    if prior:
        receipt.write_text(json.dumps(prior, indent=2), encoding='utf-8')
        print(json.dumps(prior, indent=2))
        return
    proof = json.loads((ROOT / 'outputs/job_status_20261208/lt_recovery_capacity_full.json').read_text())
    assert proof['passed'] and proof['write_fsync_bytes'] >= 2 * 1024**3
    name = 'lt_soups_recovery_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    source = REMOTE_ROOT + '/projects/geoguessr_' + name
    output = REMOTE_ROOT + '/runs/lt_soups_matched_ablations_20261207_164003_full_train'
    stage = ROOT / 'tmp' / name
    stage.mkdir(parents=True)
    args = {'kind': 'full_train', 'root': REMOTE_ROOT,
            'prepared': source + '/artifacts/streetclip_visual_split_20261110',
            'models_root': REMOTE_ROOT + '/models/foundation_v3',
            'frozen_cache': REMOTE_ROOT + '/runs/streetclip_extensions_20261112_141508/resolution672/features',
            'baseline': REMOTE_ROOT + '/runs/geobench_20261121_143145/ours',
            'subsets': source + '/artifacts/matched_ablation_full_subsets',
            'config': source + '/configs/lt_soups_full_train_ema_tau05.json',
            'reference_config': source + '/configs/lt_soups_classifier_tau05.json',
            'reference_run': REMOTE_ROOT + '/runs/lt_soups_tau05_reranker_20261203_155325', 'output': output}
    config = {'name': name, 'source': source, 'output': output, 'failed_job': '308696', 'arguments': args,
              'walltime_hours': 20, 'execution_budget_hours': 18, 'minimum_break_hours': 4,
              'requeue': False, 'dependency': None, 'automatic_next_job': False,
              'resume': 'Preserve completed seed 406, recompute seed 407 features from saved merge, train remaining seed 408; then full three-seed evaluation',
              'runtime_estimate_hours': [5, 10],
              'runtime_evidence': 'Previous job reached seed 407 feature extraction in 6h30; only one independent fine-tune remains. No 18-member random control submitted.',
              'capacity_write_fsync_proof': proof}
    (stage / 'recovery.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    files = {relative: ROOT / relative for relative in (
        'geofusion/durable_json.py', 'geofusion/residual_cache.py', 'geofusion/lt_soups_recovery.py',
        'tests/test_lt_soups_recovery.py')}
    files['recovery.json'] = stage / 'recovery.json'
    hashes = {relative: digest(p) for relative, p in files.items()}
    archive = stage / 'overlay.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for relative, p in files.items():
            tar.add(p, arcname=relative, recursive=False)
    uploaded = upload(archive, REMOTE_ROOT + '/tmp/' + name + '.tar.gz')
    remote = f'''
from pathlib import Path
from datetime import datetime,timedelta,timezone
import fcntl,hashlib,json,os,re,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();source=Path({source!r});out=Path({output!r})
old=root/'projects/geoguessr_lt_soups_matched_ablations_20261207_164003'
receipt=root/'logs/lt_soups_recovery_20261208.submission.json'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(command,**kw):
 p=subprocess.run(command,capture_output=True,text=True,**kw)
 if p.returncode:raise RuntimeError(p.stdout+p.stderr)
 return p
def fields(text):return dict(re.findall(r'(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)',text))
with receipt.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if receipt.exists():print(json.dumps(json.loads(receipt.read_text())));raise SystemExit
 assert source.resolve().is_relative_to(root) and out.resolve().is_relative_to(root)
 active=run(['squeue','-r','-u','binhvp','-h','-o','%i']).stdout.split()
 existing=[];begin=datetime.now()+timedelta(hours=4)
 for j in active:
  text=run(['scontrol','show','job','-o',j]).stdout;f=fields(text)
  if not f.get('Command','').startswith(str(root/'projects')+'/'):continue
  assert j in ('311897','308698'),'Unexpected project job; inspect before submitting'
  existing.append({{'job_id':j,'description':text.strip()}})
  if j=='308698':assert f['Reason']=='JobHeldUser'
  elif f['JobState']=='PENDING':
   begin=max(begin,datetime.fromisoformat(f['EligibleTime'])+timedelta(hours=24))
  elif f['JobState'] in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
   begin=max(begin,datetime.fromisoformat(f['EndTime'])+timedelta(hours=4))
 original_plan=json.loads((out/'experiment.json').read_text())
 assert original_plan['kind']=='full_train' and not (out/'ablation_complete.json').exists()
 source.mkdir()
 for folder in ('geofusion','geobaseline','configs','tests','artifacts/streetclip_visual_split_20261110','artifacts/matched_ablation_full_subsets'):
  if (old/folder).exists():shutil.copytree(old/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 original_hashes={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}}
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set({hashes!r})
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
 for relative,expected in {hashes!r}.items():assert sha(source/relative)==expected,relative
 for relative,expected in original_hashes.items():
  if relative!='geofusion/residual_cache.py':assert sha(source/relative)==expected,relative
 snapshot={{p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}}
 (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2))
 py=str(root/'envs/foundation_v3/bin/python')
 env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),
          CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
          OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_lt_soups.py','tests/test_lt_soups_ablations.py','tests/test_lt_soups_recovery.py'],cwd=source,env=env,timeout=120)
 (source/'cpu_tests.txt').write_text(tests.stdout+tests.stderr)
 verify="""
from pathlib import Path
from types import SimpleNamespace
import json,numpy as np,torch
from geobaseline.io import load_json,file_sha256
from geofusion.lt_soups_ablations import initialize,verify_identity
from geofusion.lt_soups_recovery import reset_torn_cache
from geofusion.durable_json import atomic_json
c=load_json('recovery.json');a=SimpleNamespace(**{{k:Path(v) if k!='kind' else v for k,v in c['arguments'].items()}})
old=load_json(a.output/'experiment.json')
config,prepared,native,subsets,plan=initialize(a)
assert plan==old,'Keep original scientific plan and all source hashes'
labels,rows,support,summary=prepared
for seed in (406,407):verify_identity(a.output/f'seed_{{seed}}',config)
done=load_json(a.output/'seed_406/training_complete.json')
assert done['inference_sha256']==file_sha256(a.output/'seed_406/inference.pt')
meta=load_json(a.output/'seed_406/features/complete.json')
assert all(file_sha256(a.output/'seed_406/features'/n)==v for n,v in meta['sha256'].items())
d=a.output/'seed_407/features';spec=load_json(d/'spec.json')
assert spec['merged_sha256']==file_sha256(a.output/'seed_407/merged.pt')
assert spec['source_sha256']==plan['source_sha256'] and spec['manifest_sha256']==plan['manifest_sha256']
for name,shape in [('global.npy',(49996,768)),('crops.npy',(49996,4,768))]:
 values=np.load(d/name,mmap_mode='r');assert values.shape==shape and values.dtype==np.float32
 for i in range(0,len(values),2048):assert np.isfinite(values[i:i+2048]).all()
assert not (a.output/'seed_408').exists()
repair=reset_torn_cache(d,spec)
atomic_json(a.output/'recovery_preparation_20261208.json',{{'original_job':'308696','completed_seed_406_verified':True,'member_407_verified':True,'scientific_plan_unchanged':True,'seed_407_cache':repair}})
print(json.dumps({{'plan_preserved':True,'seed_406_reused':True,'seed_407_recompute_features':True,'seed_408_remaining':True}}))
"""
 verification=run([py,'-c',verify],cwd=source,env=env,timeout=180)
 (source/'cpu_recovery_verification.json').write_text(verification.stdout)
 batch=source/'run_recovery.sbatch'
 batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --time=20:00:00
#SBATCH --no-requeue
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
cd {{source}}
export PYTHONPATH={{source}}:{{root}}/envs/lt_soups_deps_20261201
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 9>{{out}}/.run.lock
flock -n 9
timeout --signal=TERM --kill-after=30s 18h {{py}} -u -m geofusion.lt_soups_recovery --config {{source}}/recovery.json
""")
 run(['bash','-n',str(batch)])
 command=['sbatch','--parsable','--no-requeue','--nice=1000','--job-name=phuc_lt_recover',
  '--begin='+begin.replace(microsecond=0).isoformat(),'--chdir='+str(source),
  '--output='+str(root/'logs'/{(name+'_%j.out')!r}),
  '--error='+str(root/'logs'/{(name+'_%j.err')!r}),str(batch)]
 trial=run([command[0],'--test-only',*command[1:]])
 job=run(command).stdout.strip().split(';')[0];assert job.isdigit()
 result={{'job_id':job,'failed_job':'308696','name':{name!r},'source':str(source),'output':str(out),
  'not_before_server_local':begin.replace(microsecond=0).isoformat(),'walltime_hours':20,'execution_budget_hours':18,
  'minimum_break_hours':4,'requeue':False,'dependency':None,'automatic_next_job':False,'gpu_count':1,
  'runtime_estimate_hours':[5,10],'capacity_write_fsync_proof':{proof!r},'cpu_tests':tests.stdout,
  'cpu_recovery_verification':verification.stdout,'previous_jobs_unchanged':existing,
  'submitted_at_utc':datetime.now(timezone.utc).isoformat(),'command':command}}
 receipt.write_text(json.dumps(result,indent=2))
 description=run(['scontrol','show','job','-o',job]).stdout
 f=fields(description);assert f['TimeLimit']=='20:00:00' and f['Requeue']=='0' and f['Dependency']=='(null)'
 result['verified_slurm_description']=description.strip()
 receipt.write_text(json.dumps(result,indent=2))
 (out/'recovery_submission_20261208.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
'''
    compile(remote, 'deploy_lt_recovery_remote.py', 'exec')
    (stage / 'deploy_remote.py').write_text(remote, encoding='utf-8')
    result = remote_python(remote, timeout=420)
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
