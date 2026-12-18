"""Resume the failed OSV download and restore the original-pretrained GPU job."""
from datetime import datetime
import json
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest,SSH

SSH[:]=[s.replace('ConnectTimeout=8','ConnectTimeout=25') for s in SSH]
TESTS=['test_osv_download_retry.py','test_osv_pretrained.py','test_osv_100k.py','test_osv_adapt.py',
       'test_external_geolocation.py','test_external_evaluate.py','test_streetclip_lora_rerank.py']
FILES=['geofusion/osv_range_zip.py','geofusion/osv_pretrained_train.py',
       'hpc/prepare_osv100k_cpu.sbatch','hpc/train_osv_pretrained_35gb.sbatch',*['tests/'+name for name in TESTS]]


def main():
    receipt=ROOT/'artifacts/osv_native_download_repair.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf8')).get('submitted'):
        raise ValueError('Download-repair jobs are already submitted; inspect their receipt')
    original=json.loads((ROOT/'artifacts/osv100k_deployment.json').read_text(encoding='utf8'))
    native=json.loads((ROOT/'artifacts/osv_pretrained_deployment.json').read_text(encoding='utf8'))
    assert not native['geoguessr_checkpoints_loaded']
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    temporary=ROOT/'tmp'/('osv_download_repair_'+stamp);temporary.mkdir(parents=True)
    hashes={name:digest(ROOT/name) for name in FILES}
    archive=temporary/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in FILES:tar.add(ROOT/name,arcname=name,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/osv_download_repair_{stamp}.tar.gz')
    setup=remote_python(f'''
from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();old=Path({original['source']!r}).resolve()
source=root/'projects'/('geoguessr_osv_download_repair_'+{stamp!r})
prepared=root/'runs'/('osv100k_data_repair_'+{stamp!r})
assert old.is_relative_to(root) and not source.exists() and not prepared.exists()
for job in ({native['preparation_job']!r},{native['job_id']!r}):
 text=subprocess.check_output(['sacct','-X','-j',job,'--format=State','-Pn'],text=True)
 states=[line.split('|')[0].split()[0] for line in text.splitlines() if line.strip()]
 assert states and all(s in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY') for s in states),(job,states)
source.mkdir();inventory=json.loads((old/'snapshot_sha256.json').read_text())
for folder in ('geobaseline','geofusion','artifacts','hpc'):
 for path in (old/folder).rglob('*'):
  if not path.is_file() or '__pycache__' in path.parts:continue
  assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==inventory[path.relative_to(old).as_posix()],str(path)
 shutil.copytree(old/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{item.name for item in tar.getmembers()}}==set({hashes!r})
 assert all(item.isfile() and (source/item.name).resolve().is_relative_to(source) for item in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in {hashes!r}.items():assert hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()==sha,name
assert not list(source.rglob('*.pt'))
for name in ('prepare_osv100k_cpu.sbatch','train_osv_pretrained_35gb.sbatch'):
 subprocess.run(['bash','-n',str(source/'hpc'/name)],check=True)
tests=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q',
 *['tests/'+name for name in {TESTS!r}],'--basetemp',str(root/'tmp'/('osv_download_repair_tests_'+{stamp!r}))],
 cwd=source,capture_output=True,text=True)
(root/'logs'/('osv_download_repair_tests_'+{stamp!r}+'.txt')).write_text(tests.stdout+tests.stderr)
if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
# Reuse the sealed country/location candidates, without altering failed runs.
prepared.mkdir();previous=Path({native['prepared']!r})
sampling=json.loads((previous/'candidate_pool/sampling_complete.json').read_text())
candidate_sha=hashlib.file_digest((previous/'candidate_pool/candidates.csv').open('rb'),'sha256').hexdigest()
assert candidate_sha==sampling['sha256']
assert sampling['plan']['source_sha256']==hashlib.file_digest((source/'geofusion/osv_spatial_data.py').open('rb'),'sha256').hexdigest()
for name in ('test.csv','candidate_pool/candidates.csv','candidate_pool/sampling_complete.json'):
 target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(previous/name,target)
 assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==hashlib.file_digest((previous/name).open('rb'),'sha256').hexdigest()
image_root=Path({native['images']!r}).resolve();assert image_root.is_relative_to(root)
cached=sum(p.is_file() and p.suffix=='.jpg' for p in image_root.iterdir())
# Verify the SAME official StreetCLIP weights used in the previous native run.
pretrained=Path({native['verification']['pretrained_directory']!r})
for name,sha in {native['verification']['verified_pretrained']['sha256']!r}.items():
 assert hashlib.file_digest((pretrained/name).open('rb'),'sha256').hexdigest()==sha,name
snapshot={{p.relative_to(source).as_posix():hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}}
(source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+chr(10))
print(json.dumps({{'source':str(source),'prepared':str(prepared),'images':str(image_root),
 'cached_images_retained':cached,'candidate_sha256':candidate_sha,'test_sha256':hashlib.file_digest((prepared/'test.csv').open('rb'),'sha256').hexdigest(),
 'tests':tests.stdout.strip(),'sampling_unchanged':True,'pretrained_weights_unchanged':True}}))
''',timeout=240)
    print(json.dumps({'stage':'repair_verified',**setup}),flush=True)
    receipt.write_text(json.dumps(dict(setup,submitted=False),indent=2)+'\n',encoding='utf8')
    submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,subprocess
root=Path({REMOTE_ROOT!r});source=Path({setup['source']!r})
prepared=Path({setup['prepared']!r});output=root/'runs'/('osv_native_repair_'+{stamp!r})
record=root/'logs'/('osv_native_download_repair_'+{stamp!r}+'.submission.json')
qos=subprocess.check_output(['sacctmgr','show','qos','name=mig2-35','format=MaxWall%32,MaxTRESPJ%200','-Pn'],text=True).strip().split('|')
assert qos[0]=='3-00:00:00' and 'mem=64G' in qos[1],qos
env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_OSV100K_DATA={{prepared}},GEO_OSV100K_IMAGES='+{setup['images']!r}+f',GEO_OSV_NATIVE_OUTPUT={{output}},GEO_OSV_BASELINE_EXTERNAL='+{original['baseline_external']!r}
def command(kind,dependency=None):
 script='prepare_osv100k_cpu.sbatch' if kind=='prepare' else 'train_osv_pretrained_35gb.sbatch'
 log=str(root/'logs'/('osv_download_repair_'+kind+'_'+{stamp!r}+'_%j'))
 return ['sbatch','--parsable','--job-name=phucdt_osv_fix_'+kind,'--export',env,
  '--output='+log+'.out','--error='+log+'.err',
  *(['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes'] if dependency else []),str(source/'hpc'/script)]
def check(cmd):
 result=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
 if result.returncode:raise RuntimeError(result.stderr+result.stdout)
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 state=json.loads(record.read_text()) if record.exists() else {{'jobs':{{}},'source':str(source),'prepared':str(prepared),
 'images':{setup['images']!r},'output':str(output),'replaces_jobs':{{'prepare':{native['preparation_job']!r},'train':{native['job_id']!r}}}}}
 def commit():
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+chr(10));temp.replace(record)
 for kind in ('prepare','train'):check(command(kind))
 for kind in ('prepare','train'):
  if kind in state['jobs']:continue
  cmd=command(kind,state['jobs']['prepare'] if kind=='train' else None);check(cmd)
  result=subprocess.run(cmd,capture_output=True,text=True,check=True)
  job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
  state['jobs'][kind]=job;commit()
 state.update(submitted=True,submission_record=str(record),initialization='original-streetclip-pretrained-osv-only',
  geoguessr_checkpoints_loaded=False,seeds=[406,407,408]);commit()
 print(json.dumps(state))
''',timeout=120)
    report=dict(setup,**submitted,stamp=stamp,source_archive_sha256=uploaded['sha256'])
    receipt.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    archive_receipt=ROOT/('artifacts/osv_pretrained_deployment_'+native['stamp']+'.json')
    if not archive_receipt.exists():archive_receipt.write_bytes((ROOT/'artifacts/osv_pretrained_deployment.json').read_bytes())
    latest=dict(native,stamp=stamp,source=report['source'],prepared=report['prepared'],images=report['images'],
       job_id=report['jobs']['train'],preparation_job=report['jobs']['prepare'],output=report['output'],
       download_repair_receipt=str(receipt),tests=report['tests'],
       source_archive_sha256=report['source_archive_sha256'],replaces_jobs=report['replaces_jobs'],new_slurm_jobs=2,
       log=f"{REMOTE_ROOT}/logs/osv_download_repair_train_{stamp}_{report['jobs']['train']}.out",
       error_log=f"{REMOTE_ROOT}/logs/osv_download_repair_train_{stamp}_{report['jobs']['train']}.err")
    (ROOT/'artifacts/osv_pretrained_deployment.json').write_text(json.dumps(latest,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'submitted',**report}),flush=True)


if __name__=='__main__':main()
