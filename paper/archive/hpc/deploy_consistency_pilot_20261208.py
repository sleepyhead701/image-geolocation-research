"""Submit one paired baseline/consistency pilot with the server-sharing policy."""
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    receipt = ROOT / 'artifacts/consistency_pilot_20261208.deployment.json'
    if receipt.exists():
        print(receipt.read_text(encoding='utf-8'))
        return
    prior = remote_python(f"from pathlib import Path;import json;p=Path({REMOTE_ROOT!r})/'logs/consistency_pilot_20261208.submission.json';print(json.dumps(json.loads(p.read_text()) if p.exists() else {{}}))")
    if prior:
        receipt.write_text(json.dumps(prior, indent=2), encoding='utf-8')
        print(json.dumps(prior, indent=2))
        return
    evidence = json.loads((ROOT / 'outputs/consistency_regularization_20261208/live_preflight.json').read_text())
    assert evidence['capacity_probe']['passed'] and evidence['capacity_probe']['write_fsync_bytes'] >= 2500 * 1024**2
    seconds = sum(float(r['seconds']) for r in csv.DictReader(io.StringIO(evidence['baseline_train_history'])))
    name = 'consistency_pilot_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    source = REMOTE_ROOT + '/projects/' + name
    output = REMOTE_ROOT + '/runs/' + name
    c = {'name': name, 'root': REMOTE_ROOT, 'source': source, 'output': output,
         'prepared': source + '/artifacts/streetclip_visual_split_20261110',
         'data_root': REMOTE_ROOT + '/data/compressed_dataset',
         'baseline': REMOTE_ROOT + '/runs/geobench_20261121_143145/ours/seed_406',
         'models_root': REMOTE_ROOT + '/models/foundation_v3',
         'python': REMOTE_ROOT + '/envs/foundation_v3/bin/python', 'seed': 406,
         'arms': ['baseline', 'consistency'], 'pilot_single_seed': True,
         'manifest_sha256': 'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68',
         'train_samples': 34997, 'validation_samples': 7495, 'test_samples': 7504,
         'consistency': {'weight': .1, 'temperature': 1., 'ramp_epochs': 1.,
                         'brightness': [.85, 1.15], 'contrast': [.85, 1.15], 'jpeg_quality': [75, 95],
                         'geometric_transform': 'none', 'version': 'photometric-consistency-v1'},
         'loss': 'Original supervised logit-adjusted CE(tau=.5) on clean image + ramped .1 symmetric KL on clean/photometric logits; both views receive gradients',
         'hyperparameters_predeclared': True, 'ema': False, 'distillation': False,
         'original_six_epoch_seconds': seconds,
         'estimated_total_hours_from_original_history': (1.5 * 3 * seconds + 3 * 3600) / 3600,
         'execution_budget_hours': 18, 'walltime_hours': 20, 'maximum_concurrent_project_jobs': 1,
         'gpu_count': 1, 'minimum_break_hours': 4, 'requeue': False, 'dependency': None,
         'automatic_next_job': False, 'automatic_hyperparameter_sweep': False,
         'warmup_policy': 'Both arms reuse only the same verified original frozen-encoder warm-up head. Each LoRA is newly initialized from official StreetCLIP, not the trained baseline.',
         'fairness': 'Same seed, warm-up, initialization, six full epochs, sampling, tau=.5, optimizer, schedule, original clean supervised loss, local training and validation selection. Added consistency costs an extra view.',
         'evaluation': 'Seal both global/local/lambda selections before any new test evaluation; compare paired seed 406, not with three-seed mean as though equivalent',
         'capacity_probe': evidence['capacity_probe']}
    stage = ROOT / 'tmp' / name
    stage.mkdir(parents=True)
    inventory = {}
    for folder in ('geobaseline', 'geofusion'):
        for p in (ROOT / folder).glob('*.py'):
            inventory[p.relative_to(ROOT).as_posix()] = p
    for p in (ROOT / 'artifacts/streetclip_visual_split_20261110').glob('*'):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()] = p
    for relative in ('hpc/environment.sh', 'hpc/resource_policy.json', 'tests/test_image_consistency.py',
                     'tests/test_osv_adapt.py', 'tests/test_streetclip_lora_rerank.py',
                     'tests/test_geobench.py', 'tests/test_lt_soups_recovery.py'):
        inventory[relative] = ROOT / relative
    c['implementation_sha256'] = {relative: digest(ROOT / relative) for relative in (
        'geofusion/consistency_pipeline.py', 'geofusion/image_consistency.py', 'geofusion/osv_adapt.py',
        'geofusion/geobench_train.py', 'geofusion/streetclip_adapt.py', 'geofusion/streetclip_views.py',
        'geofusion/streetclip_lora_rerank.py', 'geobaseline/preprocessing.py')}
    config = stage / 'consistency.json'
    config.write_text(json.dumps(c, indent=2), encoding='utf-8')
    inventory['consistency.json'] = config
    hashes = {k: digest(p) for k, p in inventory.items()}
    archive = stage / 'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for relative, p in inventory.items():
            tar.add(p, arcname=relative, recursive=False)
    uploaded = upload(archive, REMOTE_ROOT + '/tmp/' + name + '.tar.gz')
    remote = f'''
from pathlib import Path
from datetime import datetime,timedelta,timezone
import fcntl,hashlib,json,os,re,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();source=Path({source!r});out=Path({output!r})
record=root/'logs/consistency_pilot_20261208.submission.json'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(command,**kwargs):
 r=subprocess.run(command,capture_output=True,text=True,**kwargs)
 if r.returncode:raise RuntimeError(r.stdout+r.stderr)
 return r
def fields(text):return dict(re.findall(r'(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)',text))
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():print(json.dumps(json.loads(record.read_text())));raise SystemExit
 assert source.resolve().is_relative_to(root) and out.resolve().is_relative_to(root)
 source.mkdir();out.mkdir()
 expected={hashes!r}
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
 for relative,checksum in expected.items():assert sha(source/relative)==checksum,relative
 (source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
 c=json.loads((source/'consistency.json').read_text())
 policy=json.loads((source/'hpc/resource_policy.json').read_text())
 assert policy['maximum_walltime_hours']==20 and not policy['automatic_requeue_or_resubmission']
 assert not policy['automatic_back_to_back_jobs'] and not policy['automatic_dependency_chains']
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',
          OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 tests=run([c['python'],'-m','pytest','-q','-p','no:cacheprovider','tests/test_image_consistency.py',
  'tests/test_osv_adapt.py','tests/test_streetclip_lora_rerank.py','tests/test_geobench.py','tests/test_lt_soups_recovery.py'],
  cwd=source,env=env,timeout=180)
 (out/'cpu_tests.txt').write_text(tests.stdout+tests.stderr)
 verify="""
from pathlib import Path
import json,torch
from geofusion.consistency_pipeline import setup
from geobaseline.io import file_sha256,load_json
c=load_json('consistency.json')
labels,rows,support,summary,warm,native=setup(c)
assert len(labels)==124 and len(rows)==49996
assert warm['dimension']==768
assert c['original_six_epoch_seconds']>7000 and c['estimated_total_hours_from_original_history']<18
for relative,sha in c['implementation_sha256'].items():assert file_sha256(relative)==sha
protected={{}}
baseline=Path(c['baseline'])
for folder in ('warmup','global','local','test'):
 for p in (baseline/folder).iterdir():
  if p.is_file():protected[p.relative_to(baseline).as_posix()]=file_sha256(p)
for name in ('inference.pt','plan.json','complete.json'):protected[name]=file_sha256(baseline/name)
Path(c['output'],'protected_baseline_sha256.json').write_text(json.dumps(protected,indent=2))
print(json.dumps({{'manifest_sha256':summary['manifest_sha256'],'warmup_verified':True,
 'official_weights_verified':True,'baseline_protected_files':len(protected),'seed':c['seed'],
 'estimated_total_hours':c['estimated_total_hours_from_original_history']}}))
"""
 preflight=run([c['python'],'-c',verify],cwd=source,env=env,timeout=120)
 (out/'cpu_preflight.json').write_text(preflight.stdout)
 begin=datetime.now()+timedelta(hours=4);before=[]
 jobs=run(['squeue','-r','-u','binhvp','-h','-o','%i']).stdout.split()
 for job in jobs:
  text=run(['scontrol','show','job','-o',job]).stdout;f=fields(text)
  if not f.get('Command','').startswith(str(root/'projects')+'/'):continue
  assert job in ('311897','322256','308698'),'Unexpected project job; inspect before queuing'
  before.append({{'job_id':job,'description':text.strip()}})
  if f['JobState']=='PENDING' and f.get('Reason')=='JobHeldUser':continue
  if f['JobState']=='PENDING':
   eligible=datetime.fromisoformat(f['EligibleTime'])
   assert f['TimeLimit']=='20:00:00'
   begin=max(begin,eligible+timedelta(hours=24))
  elif f['JobState'] in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
   begin=max(begin,datetime.fromisoformat(f['EndTime'])+timedelta(hours=4))
 batch=source/'run_consistency.sbatch'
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
source {{source}}/hpc/environment.sh
cd {{source}}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
timeout --signal=TERM --kill-after=30s 18h {{c['python']}} -u -m geofusion.consistency_pipeline --config {{source}}/consistency.json
""")
 run(['bash','-n',str(batch)])
 command=['sbatch','--parsable','--no-requeue','--nice=1000','--job-name=phuc_consistency',
  '--begin='+begin.replace(microsecond=0).isoformat(),'--chdir='+str(source),
  '--output='+str(root/'logs'/{(name+'_%j.out')!r}),
  '--error='+str(root/'logs'/{(name+'_%j.err')!r}),str(batch)]
 trial=run([command[0],'--test-only',*command[1:]])
 job=run(command).stdout.strip().split(';')[0];assert job.isdigit()
 result={{'job_id':job,'name':{name!r},'source':str(source),'output':str(out),
  'arms':c['arms'],'seed':406,'pilot_single_seed':True,'epochs_each':6,'test_samples_each':7504,
  'consistency':c['consistency'],'distillation':False,'gpu_count':1,'gpu_type':'2g.35gb',
  'execution_budget_hours':18,'walltime_hours':20,'minimum_break_hours':4,'requeue':False,
  'dependency':None,'automatic_next_job':False,'not_before_server_local':begin.replace(microsecond=0).isoformat(),
  'estimated_total_hours_from_original_history':c['estimated_total_hours_from_original_history'],
  'gpu_runtime_admission_required':True,'cpu_tests':tests.stdout,'cpu_preflight':preflight.stdout,
  'previous_jobs_unchanged':before,'submitted_at_utc':datetime.now(timezone.utc).isoformat(),'command':command}}
 record.write_text(json.dumps(result,indent=2))
 text=run(['scontrol','show','job','-o',job]).stdout;f=fields(text)
 assert f['TimeLimit']=='20:00:00' and f['Requeue']=='0' and f['Dependency']=='(null)'
 result['verified_slurm_description']=text.strip()
 record.write_text(json.dumps(result,indent=2));(out/'submission.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
'''
    compile(remote, 'submit_consistency_pilot_remote.py', 'exec')
    (stage / 'deploy_remote.py').write_text(remote, encoding='utf-8')
    result = remote_python(remote, timeout=420)
    result['source_archive_sha256'] = uploaded['sha256']
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'outputs/consistency_regularization_20261208/config.json').write_text(json.dumps(c, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
