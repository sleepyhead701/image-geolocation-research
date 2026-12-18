"""Replace the 100k GeoGuessr-initialized trainer with one native StreetCLIP job."""
from datetime import datetime
import json
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest,SSH

SSH[:]=[value.replace('ConnectTimeout=8','ConnectTimeout=25') for value in SSH]
TESTS=['test_osv_pretrained.py','test_osv_100k.py','test_osv_adapt.py',
       'test_external_geolocation.py','test_external_evaluate.py','test_streetclip_lora_rerank.py']
FILES=['geofusion/osv_pretrained_train.py','hpc/train_osv_pretrained_35gb.sbatch',
       *['tests/'+name for name in TESTS]]


def main():
    receipt=ROOT/'artifacts/osv_pretrained_deployment.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf8')).get('submitted'):
        raise ValueError('The original-pretrained replacement is already submitted')
    old=json.loads((ROOT/'artifacts/osv100k_deployment.json').read_text(encoding='utf8'))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    temporary=ROOT/'tmp'/('osv_native_'+stamp);temporary.mkdir(parents=True)
    hashes={name:digest(ROOT/name) for name in FILES}
    archive=temporary/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in FILES:tar.add(ROOT/name,arcname=name,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/osv_native_source_{stamp}.tar.gz')
    setup=remote_python(f'''
from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();old=Path({old['source']!r}).resolve()
source=root/'projects'/('geoguessr_osv_native_'+{stamp!r})
assert old.is_relative_to(root) and not source.exists();source.mkdir()
inventory=json.loads((old/'snapshot_sha256.json').read_text())
for folder in ('geobaseline','geofusion','hpc'):
 for path in (old/folder).rglob('*'):
  if not path.is_file() or '__pycache__' in path.parts:continue
  assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==inventory[path.relative_to(old).as_posix()],str(path)
 shutil.copytree(old/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
# Label names are test metadata, not model weights. Copy only this tiny JSON.
label_source=old/'artifacts/visual_split/labels.json'
assert hashlib.file_digest(label_source.open('rb'),'sha256').hexdigest()==inventory['artifacts/visual_split/labels.json']
(source/'artifacts/visual_split').mkdir(parents=True)
shutil.copyfile(label_source,source/'artifacts/visual_split/labels.json')
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{item.name for item in tar.getmembers()}}==set({hashes!r})
 assert all(item.isfile() and (source/item.name).resolve().is_relative_to(source) for item in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in {hashes!r}.items():assert hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()==sha,name
assert not list(source.rglob('*.pt')),'Code snapshot must not contain a fine-tuned model checkpoint'
batch=source/'hpc/train_osv_pretrained_35gb.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
script=batch.read_text()
assert '--array' not in script and '--all-seeds' in script
assert all(value not in script for value in ('--suite','--adapted','--baseline-external','--old-prepared'))
tests=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q',
 *['tests/'+name for name in {TESTS!r}],'--basetemp',str(root/'tmp'/('osv_native_tests_'+{stamp!r}))],
 cwd=source,capture_output=True,text=True)
if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
snapshot={{p.relative_to(source).as_posix():hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}}
(source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+chr(10))
print(json.dumps({{'source':str(source),'tests':tests.stdout.strip(),'source_files':len(snapshot)}}))
''',timeout=240)
    print(json.dumps({'stage':'source_verified',**setup}),flush=True)
    source=setup['source']
    verify_code='''
from pathlib import Path
import json,sys
import torch
from PIL import Image
from geobaseline.io import load_json
from geofusion.foundation_backbones import download_model,load_encoder
from geofusion.foundation_train import source_fingerprint
from geofusion.osv_pretrained_train import INITIALIZATION,fresh_lora,fresh_local,native_features
root=Path(sys.argv[1]);torch.set_num_threads(2)
warmup_source_files=source_fingerprint()
directory=download_model('streetclip',root/'models/foundation_v3')
proof=load_json(directory/'verified_weights.json')
assert proof['spec']['repo']=='geolocal/StreetCLIP'
assert proof['spec']['revision']=='e3561ba2ad9bf14c9efd6b0092607b8497efbfea'
model,processor=load_encoder('streetclip',directory,torch.device('cpu'))
images=[Image.new('RGB',(910,512),(70,110,150))]
before=native_features('streetclip',images,model,processor,torch.device('cpu'))
adapter=fresh_lora(model,406)
after=native_features('streetclip',images,model,processor,torch.device('cpu'))
torch.testing.assert_close(before,after,rtol=0,atol=0)
head=fresh_local(before.shape[1],124,406,torch.device('cpu'))
assert head.linear.weight.shape==(124,before.shape[1])
print(json.dumps({'initialization':INITIALIZATION,'pretrained_directory':str(directory),
 'verified_pretrained':proof,'native_forward_unchanged_by_zero_lora':True,
 'fresh_head_shape':list(head.linear.weight.shape),'adapter':adapter,
 'geoguessr_checkpoints_loaded':False,'warmup_source_files':warmup_source_files}))
'''
    verified=remote_python(f'''
from pathlib import Path
import subprocess,json
root=Path({REMOTE_ROOT!r});source=Path({source!r})
result=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{verify_code!r},str(root)],
 cwd=source,capture_output=True,text=True)
if result.returncode:raise RuntimeError(result.stdout+result.stderr)
print(result.stdout.strip().splitlines()[-1])
''',timeout=240)
    info={'stamp':stamp,**setup,'verification':verified,'submitted':False,
          'prepared':old['prepared'],'images':old['images'],'preparation_job':old['jobs']['prepare'],
          'train_images':100000,'validation_images':10000,'test_images':10000,'seeds':[406,407,408],
          'new_slurm_jobs':1,'old_train_replay_images':0,'initialization':'Original StreetCLIP only',
          'source_archive_sha256':uploaded['sha256']}
    receipt.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'native_pretrained_verified','pretrained_directory':verified['pretrained_directory'],
                      'geoguessr_checkpoints_loaded':False,'head_shape':verified['fresh_head_shape']}),flush=True)
    submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
record=root/'logs'/('osv_native_'+{stamp!r}+'.submission.json')
output=root/'runs'/('osv_native_'+{stamp!r})
prep_job={old['jobs']['prepare']!r}
states=subprocess.check_output(['sacct','-X','-j',prep_job,'--format=State','-Pn'],text=True).strip().splitlines()
assert states and all(s.split('|')[0] in ('PENDING','RUNNING','COMPLETED','CONFIGURING') for s in states),states
qos=subprocess.check_output(['sacctmgr','show','qos','name=mig2-35','format=MaxWall%32,MaxTRESPJ%200','-Pn'],text=True).strip().split('|')
assert qos[0]=='3-00:00:00' and 'mem=64G' in qos[1],qos
env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_OSV100K_DATA='+{old['prepared']!r}+',GEO_OSV100K_IMAGES='+{old['images']!r}+f',GEO_OSV_NATIVE_OUTPUT={{output}}'
log=str(root/'logs'/('osv_native_'+{stamp!r}+'_%j'))
command=['sbatch','--parsable','--job-name=phucdt_osv_native','--dependency=afterok:'+prep_job,
 '--kill-on-invalid-dep=yes','--export',env,'--output='+log+'.out','--error='+log+'.err',
 str(source/'hpc/train_osv_pretrained_35gb.sbatch')]
preflight=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True)
if preflight.returncode:raise RuntimeError(preflight.stderr+preflight.stdout)
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():state=json.loads(record.read_text())
 else:
  result=subprocess.run(command,capture_output=True,text=True,check=True)
  job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
  state={{'job_id':job,'source':str(source),'output':str(output),'preparation_job':prep_job,
   'prepared':{old['prepared']!r},'images':{old['images']!r},'submitted':True,
   'log':log.replace('%j',job)+'.out','error_log':log.replace('%j',job)+'.err',
   'initialization':'original-streetclip-pretrained-osv-only','geoguessr_checkpoints_loaded':False,
   'seeds':[406,407,408],'new_slurm_jobs':1,'replaced_jobs':[]}}
 def commit():
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+chr(10));temp.replace(record)
 commit()
 # Replacement is concrete before stopping only the superseded trainer/summary.
 for name in ('summary','train'):
  job={old['jobs']!r}[name]
  if job in state['replaced_jobs']:continue
  text=subprocess.check_output(['sacct','-X','-j',job,'--format=State','-Pn'],text=True)
  active=any(line.split('|')[0] in ('PENDING','RUNNING','CONFIGURING','SUSPENDED') for line in text.splitlines())
  if active:
   details=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
   fields=dict(item.split('=',1) for item in details.split() if '=' in item)
   assert fields.get('WorkDir')==str(root) and fields.get('Command','').startswith({old['source']!r}+'/hpc/'),fields
   subprocess.run(['scancel',job],check=True,capture_output=True,text=True)
  state['replaced_jobs'].append(job);commit()
 print(json.dumps(state))
''',timeout=120)
    info.update(submitted);receipt.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    old['superseded_training_by']={'job_id':submitted['job_id'],'receipt':str(receipt),
          'reason':'User requested original pretrained StreetCLIP; GeoGuessr-initialized trainer and summary replaced',
          'preparation_job_retained':old['jobs']['prepare']}
    (ROOT/'artifacts/osv100k_deployment.json').write_text(json.dumps(old,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'submitted',**submitted}),flush=True)


if __name__=='__main__':main()
