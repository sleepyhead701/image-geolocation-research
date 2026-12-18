"""Submit the user-approved single-arm, 24-hour pilot, idempotently."""
import json
from pathlib import Path

from deploy_gated_v2 import ROOT, digest, remote_python


def main():
    folder = ROOT / 'outputs/geographic_cue_pilot_20261210/approved_24h_v2'
    approval = json.loads((folder / 'APPROVAL.json').read_text(encoding='utf-8'))
    review = json.loads((folder / 'REVIEW.json').read_text(encoding='utf-8'))
    c = json.loads((folder / 'geographic_cue_pilot_20261210.json').read_text(encoding='utf-8'))
    if digest(folder / 'source.tar.gz') != approval['approved_archive_sha256']:
        raise ValueError('Approved archive changed')
    if c['slurm']['time'] != '24:00:00' or c['baseline_retraining'] or c['train_arms'] != ['geographic_cues']:
        raise ValueError('Outside the user-approved scope')
    remote = f'''
from pathlib import Path
from datetime import datetime,timedelta,timezone
import fcntl,hashlib,json,os,re,subprocess
root=Path({c['root']!r});source=Path({c['source']!r});out=Path({c['output']!r})
record=root/'logs/geographic_cue_pilot_20261210.submission.json'
intent=root/'logs/geographic_cue_pilot_20261210.submission_intent.json'
expected={review['files_sha256']!r}

def atomic(path,value):
 data=(json.dumps(value,indent=2)+chr(10)).encode()
 temp=path.with_name(path.name+'.tmp')
 with temp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 assert temp.read_bytes()==data
 temp.replace(path)

def run(command):
 p=subprocess.run(command,capture_output=True,text=True)
 if p.returncode:raise RuntimeError(str(command)+': '+p.stdout+p.stderr)
 return p.stdout.strip()

def fields(text):return dict(re.findall(r'(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)',text))

def seconds(value):
 days,clock=value.split('-',1) if '-' in value else ('0',value)
 pieces=list(map(int,clock.split(':')))
 if len(pieces)==2:pieces=[0,*pieces]
 assert len(pieces)==3
 return int(days)*86400+pieces[0]*3600+pieces[1]*60+pieces[2]

with (root/'logs/geographic_cue_pilot_20261210.submit.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():
  prior=json.loads(record.read_text())
  assert prior['source_archive_sha256']=={approval['approved_archive_sha256']!r}
  print(json.dumps(prior));raise SystemExit
 assert source.resolve().is_relative_to(root/'projects') and out.resolve().is_relative_to(root/'runs')
 for name,checksum in expected.items():
  with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum,name
 ready=json.loads((root/'logs/geographic_cue_pilot_20261210.ready.json').read_text())
 preflight=json.loads((root/'logs/geographic_cue_pilot_20261210.v2_preflight.json').read_text())
 assert ready['returncode']==0 and preflight['setup_returncode']==0 and preflight['slurm_test_only_returncode']==0
 assert preflight['archive_sha256']=={approval['approved_archive_sha256']!r}
 teacher_check=json.loads((out/'teacher_structure_preflight.json').read_text())
 assets=json.loads((root/'logs/geographic_cue_pilot_20261210.assets.json').read_text())
 assert not teacher_check['missing_keys'] and not teacher_check['shape_mismatches'] and not teacher_check['test_images_used']
 assert assets['config_sha256']==hashlib.file_digest((source/'configs/geographic_cue_pilot_20261210.json').open('rb'),'sha256').hexdigest()
 now=datetime.now();begin=now.replace(microsecond=0);existing=[];project_queue=[];held_before=None
 history=run(['sacct','-X','-n','-P','-u','binhvp','-S',(now-timedelta(days=2)).replace(microsecond=0).isoformat(),
              '--format=JobIDRaw,JobName%128,End,State,WorkDir%256'])
 for line in history.splitlines():
  row=[x.strip() for x in line.split('|')]
  if len(row)<5:continue
  job,name,end,state,workdir=row[:5]
  if workdir==str(source) and name=='phuc_geo_cues':existing.append({{'job_id':job,'state':state}})
  if not name.startswith('phuc_') or (workdir!=str(root) and not workdir.startswith(str(root)+'/')):continue
  if end not in ('Unknown','None',''):
   ended=datetime.fromisoformat(end)
   if ended<=now:begin=max(begin,ended+timedelta(hours=4,minutes=1))
 for job in run(['squeue','-r','-u','binhvp','-h','-o','%i']).split():
  description=run(['scontrol','show','job',job,'-o']);f=fields(description)
  if not f.get('Command','').startswith(str(root/'projects')+'/'):continue
  project_queue.append({{'job_id':job,'description':description}})
  if f.get('Command')==str(source/'hpc/run_geographic_cue_pilot_35gb.sbatch'):
   existing.append({{'job_id':job,'state':f['JobState']}});continue
  if job=='308698':held_before=f.get('Reason')
  if f.get('Reason')=='JobHeldUser':continue
  if f['JobState'] in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
   assert f['EndTime'] not in ('Unknown','None')
   begin=max(begin,datetime.fromisoformat(f['EndTime'])+timedelta(hours=4,minutes=1))
  elif f['JobState']=='PENDING':
   assert f['EligibleTime'] not in ('Unknown','None')
   begin=max(begin,datetime.fromisoformat(f['EligibleTime'])+timedelta(seconds=seconds(f['TimeLimit']),hours=4,minutes=1))
 assert held_before=='JobHeldUser','Keep the existing random-control job held'
 unique={{x['job_id']:x for x in existing}}
 if unique:
  assert len(unique)==1,'Unexpected duplicate jobs; stop and inspect'
  old=next(iter(unique.values()))
  result={{'job_id':old['job_id'],'source':str(source),'output':str(out),'adopted_existing_job':True,
          'state_at_adoption':old['state'],'source_archive_sha256':{approval['approved_archive_sha256']!r}}}
  atomic(record,result);print(json.dumps(result));raise SystemExit
 batch=source/'hpc/run_geographic_cue_pilot_35gb.sbatch'
 run(['bash','-n',str(batch)])
 command=['sbatch','--parsable','--no-requeue','--time=24:00:00','--begin='+begin.isoformat(),str(batch)]
 trial=subprocess.run([command[0],'--test-only',*command[1:]],capture_output=True,text=True)
 if trial.returncode:raise RuntimeError(trial.stdout+trial.stderr)
 atomic(intent,{{'authorized':True,'command':command,'source_archive_sha256':{approval['approved_archive_sha256']!r},
                'at_utc':datetime.now(timezone.utc).isoformat(),'state':'about_to_submit'}})
 job=run(command).split(';')[0];assert job.isdigit()
 result={{'job_id':job,'job_name':'phuc_geo_cues','source':str(source),'output':str(out),
  'submitted_at_utc':datetime.now(timezone.utc).isoformat(),'not_before_server_local':begin.isoformat(),
  'source_archive_sha256':{approval['approved_archive_sha256']!r},'command':command,
  'train_arms':['geographic_cues'],'baseline_retraining':False,'seed':406,'epochs':6,
  'gpu':'1 x MIG 2g.35gb','walltime_hours':24,'internal_timeout':None,'runtime_admission_gate':False,
  'requeue':False,'dependency':None,'automatic_next_job':False,'minimum_break_hours':4,
  'previous_project_jobs_unchanged':project_queue,'slurm_test_only':trial.stdout+trial.stderr,
  'cpu_tests':'22 passed on identical training implementation; local archive metadata regression passed',
  'teacher_preflight':teacher_check,'teacher_assets':assets,
  'packaging_fix':'Preserved original dataset metadata bytes in isolated v2 snapshot'}}
 # Persist job ID immediately, before further verification or network output.
 atomic(record,result);atomic(out/'submission.json',result)
 description=run(['scontrol','show','job',job,'-o']);f=fields(description)
 assert seconds(f['TimeLimit'])==24*3600 and f['Requeue']=='0' and f['Dependency']=='(null)'
 assert f['Command']==str(batch) and f['TresPerNode']=='gres/gpu:2g.35gb:1'
 held=fields(run(['scontrol','show','job','308698','-o']))
 assert held['Reason']=='JobHeldUser'
 result['verified_slurm_description']=description
 result['verified_state']=f['JobState'];result['verified_reason']=f['Reason']
 atomic(record,result);atomic(out/'submission.json',result)
 print(json.dumps(result))
'''
    compile(remote, 'submit_geographic_cue_remote.py', 'exec')
    audit = ROOT / 'tmp/geographic_cue_submit_20261210'
    audit.mkdir(parents=True, exist_ok=True)
    (audit / 'submit_remote.py').write_text(remote, encoding='utf-8')
    result = remote_python(remote, timeout=90)
    receipt = ROOT / 'artifacts/geographic_cue_pilot_20261210.deployment.json'
    receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
