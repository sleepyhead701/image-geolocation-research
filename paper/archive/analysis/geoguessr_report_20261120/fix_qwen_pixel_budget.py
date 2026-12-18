"""Replace only the misconfigured Qwen evaluation; preserve its partial output."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
native=json.loads((root/'artifacts/geobench_vlm_deployment.json').read_text())
gaea=json.loads((root/'artifacts/geobench_gaea_deployment.json').read_text())
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
campaign=json.loads((Path(__file__).parent/'campaign.json').read_text(encoding='utf8'))
files={name:h.upload(root/name,h.REMOTE_ROOT+'/tmp/pixel_fix_'+Path(name).name+'_'+h.digest(root/name)[:12])
       for name in ('geofusion/geobench_vlm.py','tests/test_geobench_processor.py')}
result=h.remote_python(f'''
import fcntl,hashlib,json,re,subprocess
from pathlib import Path
from datetime import datetime,timezone
root=Path({h.REMOTE_ROOT!r}).resolve()
transaction=root/'logs/geobench_qwen_pixel_budget_fix.json'
lock=(root/'tmp/geobench_qwen_pixel_budget_fix.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
if transaction.exists():
 value=json.loads(transaction.read_text())
 if value.get('phase')=='COMPLETE':print(json.dumps(value));raise SystemExit(0)
 raise RuntimeError('A prior transaction requires inspection before retry: '+str(value))
native={native!r};gaea={gaea!r};report={report!r};campaign={campaign!r}
old=next(j for j in native['jobs'] if j['model']=='qwen2');old_id=old['evaluate_job']
assert old_id=='91726'
live=subprocess.check_output(['squeue','-h','-u','binhvp','-o','%i|%j|%T'],text=True)
live={{row.split('|')[0]:row.split('|')[1:] for row in live.strip().splitlines()}}
assert live[old_id][0]=='geo_qwen2_eva' and live[old_id][1]=='RUNNING'
assert live[report['job_id']]==['geo_final_report','PENDING']
for receipt in (native,gaea):
 source=Path(receipt['source']).resolve();assert source.is_relative_to(root)
 for job in receipt['jobs']:
  if job['evaluate_job']==old_id:continue
  assert live[job['evaluate_job']][1]=='PENDING',job
  assert not (Path(job['output'])/'plan.json').exists(),job
 for name,asset in {files!r}.items():
  path=source/name;snapshot_path=source/'snapshot_sha256.json';snapshot=json.loads(snapshot_path.read_text())
  if path.exists():
   previous=hashlib.sha256(path.read_bytes()).hexdigest();assert snapshot[name]==previous
   backup=source/'source_history'/(path.stem+'_'+previous+path.suffix);backup.parent.mkdir(exist_ok=True)
   if not backup.exists():backup.write_bytes(path.read_bytes())
   snapshot[backup.relative_to(source).as_posix()]=previous
  path.write_bytes(Path(asset['path']).read_bytes());compile(path.read_text(),str(path),'exec')
  snapshot[name]=hashlib.sha256(path.read_bytes()).hexdigest();snapshot_path.write_text(json.dumps(snapshot,indent=2))
 tested=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q',
  'tests/test_geobench_processor.py'],cwd=source,capture_output=True,text=True,check=True)
old_output=old['output'];new_output=old_output+'_pixels802816_v2'
source=Path(native['source']);original=source/'qwen2_evaluate.sbatch'
text=original.read_text();assert text.count(old_output)==2
text=text.replace(old_output,new_output)
batch=source/'qwen2_pixels802816_evaluate.sbatch';batch.write_text(text)
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--job-name=geo_qwen2_eva',
 f'--output={{root}}/logs/qwen2_pixels802816_%j.out',f'--error={{root}}/logs/qwen2_pixels802816_%j.err',str(batch)]
subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True,check=True)
assert (root/'models/geobench/qwen2_89644892e4d8/verified_download.json').exists()
new_id=subprocess.check_output(command,text=True).strip().split(';')[0];assert new_id.isdigit()
value={{'phase':'SUBMITTED','old_job_id':old_id,'new_job_id':new_id,'old_output_preserved':old_output,
 'new_output':new_output,'as_of_utc':datetime.now(timezone.utc).isoformat(),
 'reason':'Fast Qwen processor ignored max_pixels unless its size.longest_edge is set; validated on one validation image',
 'policy':'Different preprocessing uses a fresh output, never a compatible-journal migration'}}
transaction.write_text(json.dumps(value,indent=2))
expected=[new_id if j==old_id else j for j in report['dependencies']]
# Previously satisfied jobs may already have left the Slurm controller. Keep
# all expected IDs in the scientific record, and only unresolved live IDs in
# the controller dependency expression.
live_now=subprocess.check_output(['squeue','-h','-u','binhvp','-o','%i'],text=True).split()
unresolved=[j for j in expected if j in live_now]
assert new_id in unresolved and old_id not in unresolved
dependency='afterok:'+':'.join(unresolved)
subprocess.run(['scontrol','update','JobId='+report['job_id'],'Dependency='+dependency],capture_output=True,text=True,check=True)
actual=subprocess.check_output(['scontrol','show','job',report['job_id'],'-o'],text=True)
actual_dependency=re.search(r'\\bDependency=(\\S+)',actual).group(1)
assert new_id in re.findall(r'\\d+',actual_dependency) and old_id not in re.findall(r'\\d+',actual_dependency)
value.update(phase='DEPENDENCY_UPDATED',controller_dependency=actual_dependency)
transaction.write_text(json.dumps(value,indent=2))
for entry in campaign['entries']:
 if entry['key']=='qwen2':entry['output']=new_output
campaign['evaluation_jobs']=[new_id if j==old_id else j for j in campaign['evaluation_jobs']]
for job in campaign['jobs']:
 if job['job_id']==old_id:job['job_id']=new_id
campaign.setdefault('superseded_jobs',[]).append(dict(value))
report['dependencies']=expected;report['processor_revision']=dict(value)
old.update(evaluate_job=new_id,output=new_output,supersedes_job_id=old_id)
campaign_path=Path(report['source'])/'campaign.json'
old_campaign=campaign_path.with_name('campaign_before_pixel_budget_fix.json')
assert not old_campaign.exists();old_campaign.write_bytes(campaign_path.read_bytes())
campaign_path.write_text(json.dumps(campaign,indent=2,ensure_ascii=False))
subprocess.run(['scancel',old_id],capture_output=True,text=True,check=True)
value.update(phase='COMPLETE',only_cancelled_job=old_id,campaign=campaign,report=report,native=native,
 training_jobs_untouched=['91668','91670','91672'])
transaction.write_text(json.dumps(value,indent=2))
print(json.dumps(value))
''',timeout=180)
for name,key in (('geobench_vlm_deployment.json','native'),('geobench_report_deployment.json','report')):
    path=root/'artifacts'/name;backup=path.with_name(path.stem+'_before_pixel_fix.json')
    if not backup.exists():backup.write_bytes(path.read_bytes())
    path.write_text(json.dumps(result[key],indent=2),encoding='utf8')
(Path(__file__).parent/'campaign.json').write_text(json.dumps(result['campaign'],ensure_ascii=False,indent=2),encoding='utf8')
(root/'artifacts/geobench_qwen_pixel_budget_fix.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps({k:result[k] for k in ('phase','old_job_id','new_job_id','new_output',
    'only_cancelled_job','training_jobs_untouched')},indent=2))
