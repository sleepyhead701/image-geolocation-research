"""Read-only current phase and three-seed status for jobs 234058 and 237631."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python


if __name__=='__main__':
    receipts={
        'clahe':json.loads((ROOT/'artifacts/streetclip_clahe_recovery_20261201_112323.deployment.json').read_text()),
        'ltsoups':json.loads((ROOT/'artifacts/lt_soups_geolocation_20261201_171212.deployment.json').read_text())}
    jobs={method:{key:receipt[key] for key in ('job_id','source','output','log','error_log')}
          for method,receipt in receipts.items()}
    code=r'''
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,re,subprocess
jobs=JOBS
def run(args):
 p=subprocess.run(args,capture_output=True,text=True)
 return {'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip()}
def read(path):return json.loads(path.read_text())
result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'jobs':{}}
ids=','.join(job['job_id'] for job in jobs.values())
result['queue']=run(['squeue','-h','-j',ids,'-o','%i|%j|%T|%M|%R'])
result['accounting']=run(['sacct','-nPX','-j',ids,'-o','JobID,State,Elapsed,ExitCode,Start,End'])
for method,job in jobs.items():
 output=Path(job['output']);info=run(['scontrol','show','job',job['job_id']])
 fields=dict(re.findall(r'([A-Za-z][A-Za-z0-9_:/]*)=(.*?)(?=\s+[A-Za-z][A-Za-z0-9_:/]*=|$)',info['stdout'],re.S))
 item={**job,'scheduler':{k:fields.get(k,'').strip() for k in
     ('JobState','Reason','Dependency','RunTime','SubmitTime','StartTime','EndTime')},
     'output_exists':output.exists(),'complete':(output/'complete.json').is_file(),'seeds':[]}
 for seed in (406,407,408):
  if method=='clahe':
   heads={variant:(output/f'train/{variant}/seed_{seed}/training_complete.json').is_file()
       for variant in ('original_crops_retrained','clahe_crops')}
   cache=output/f'clahe_features/seed_{seed}'
   item['seeds'].append({'seed':seed,'head_completion':heads,
       'cache_progress':read(cache/'progress.json') if (cache/'progress.json').is_file() else None,
       'test_metrics':(output/f'seed_{seed}/clahe_crops/test/metrics.json').is_file()})
  else:
   folder=output/f'seed_{seed}'
   item['seeds'].append({'seed':seed,'training_complete':(folder/'training_complete.json').is_file(),
       'finetunes_complete':sum((folder/f'members/cap_{cap}_member_{branch}/finetune/training_complete.json').is_file()
           for cap in (64,256,1024) for branch in (0,1)),
       'selection_sealed':(folder/'selection_sealed_before_test.json').is_file(),
       'test_metrics':(folder/'ltsoups_rerank/test/metrics.json').is_file()})
 for name in ('log','error_log'):
  path=Path(job[name])
  if path.exists():
   with path.open('rb') as f:f.seek(max(0,path.stat().st_size-3000));tail=f.read().decode('utf-8',errors='replace')
   item[name+'_tail']=tail
 result['jobs'][method]=item
cache=Path('/datastore/binhvp/DinhThienPhuc/runs/streetclip_crop_trials_20261130_215818_clahe/clahe_features/seed_406')
meta=read(cache/'complete.json')
with (cache/'crops.npy').open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
assert actual==meta['sha256'] and meta['images']==49996
result['old_clahe_seed_406_cache']={'images':meta['images'],'sha256_verified':True,
 'note':'Completed preprocessing cache from the previous run, not a completed new training seed'}
print(json.dumps(result))
'''.replace('JOBS',repr(jobs))
    report=remote_python(code,timeout=150)
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    path=ROOT/'outputs'/f'clahe_ltsoups_status_{stamp}.json'
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'path':str(path),**report},ensure_ascii=False))
