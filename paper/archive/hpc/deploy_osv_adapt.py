"""Verify and submit the isolated, balanced OSV adaptation pipeline."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


FILES=['geofusion/osv_range_zip.py','geofusion/osv_spatial_data.py','geofusion/osv_adapt.py',
       'geofusion/external_dedup.py','tests/test_osv_adapt.py','tests/test_external_geolocation.py',
       'hpc/prepare_osv_adapt_cpu.sbatch','hpc/train_osv_adapt_35gb.sbatch',
       'hpc/summarize_osv_adapt_cpu.sbatch','hpc/run_osv_adapt.sh','OSV_ADAPT_FINETUNE.md']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace-failed',action='store_true',help='Preserve and replace a failed preparation chain')
    args=parser.parse_args()
    receipt=ROOT/'artifacts/osv_adapt_deployment.json'
    replaces={}
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf8')).get('submitted'):
        if not args.replace_failed:
            raise RuntimeError('This pilot has already been submitted; inspect its receipt instead of duplicating it')
        previous=json.loads(receipt.read_text(encoding='utf8'))
        replaces=previous['jobs']
        verification=remote_python(f'''
import json,subprocess
states={{}}
for name,job in {replaces!r}.items():
 text=subprocess.check_output(['sacct','-X','-j',job,'--format=State','-Pn'],text=True)
 values=[line.split('|')[0].split()[0] for line in text.splitlines() if line.strip()]
 assert values and all(s in ('FAILED','OUT_OF_MEMORY','CANCELLED','TIMEOUT','NODE_FAIL') for s in values),(job,values)
 states[name]=values
print(json.dumps(states))
''')
        historical=receipt.with_name('osv_adapt_deployment_'+previous['stamp']+'.json')
        if not historical.exists():historical.write_bytes(receipt.read_bytes())
        print(json.dumps({'stage':'failed_chain_verified','jobs':replaces,'states':verification}),flush=True)
    repair=json.loads((ROOT/'artifacts/osv_preparation_repair.json').read_text(encoding='utf8'))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    temporary=ROOT/'tmp'/('osv_adapt_deploy_'+stamp);temporary.mkdir(parents=True)
    hashes={name:digest(ROOT/name) for name in FILES}
    archive=temporary/'overlay.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in FILES:tar.add(ROOT/name,arcname=name,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/osv_adapt_source_{stamp}.tar.gz')
    setup=remote_python(f'''
from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve()
original=Path({repair['source']!r})
source=root/'projects'/('geoguessr_osv_adapt_'+{stamp!r})
assert original.resolve().is_relative_to(root) and not source.exists()
source.mkdir()
inventory=json.loads((original/'snapshot_sha256.json').read_text())
for folder in ('geobaseline','geofusion','artifacts','hpc'):
 for path in (original/folder).rglob('*'):
  if not path.is_file() or '__pycache__' in path.parts:continue
  assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==inventory[path.relative_to(original).as_posix()],str(path)
 shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{p.name for p in tar.getmembers()}}==set({hashes!r})
 assert all(p.isfile() and (source/p.name).resolve().is_relative_to(source) for p in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in {hashes!r}.items():assert hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()==sha,name
for name in ('prepare_osv_adapt_cpu.sbatch','train_osv_adapt_35gb.sbatch','summarize_osv_adapt_cpu.sbatch','run_osv_adapt.sh'):
 subprocess.run(['bash','-n',str(source/'hpc'/name)],check=True)
python=root/'envs/foundation_v3/bin/python'
tests=subprocess.run([str(python),'-m','pytest','-q','tests/test_osv_adapt.py','tests/test_external_geolocation.py',
 '--basetemp',str(root/'tmp'/('osv_adapt_tests_'+{stamp!r}))],cwd=source,capture_output=True,text=True)
if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
snapshot={{p.relative_to(source).as_posix():hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='snapshot_sha256.json'}}
(source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+'\\n')
print(json.dumps({{'source':str(source),'tests':tests.stdout.strip(),'source_files':len(snapshot)}}))
''',timeout=240)
    print(json.dumps({'stage':'snapshot_and_tests_verified',**setup}),flush=True)
    source=setup['source']
    validation_code='''
from pathlib import Path
import hashlib,json,sys
from geobaseline.io import load_prepared,load_json
from geofusion.streetclip_xai_rerank import verify_sources
root=Path(sys.argv[1]);source=Path(sys.argv[2])
metadata=root/'data/osv_train_adapt_cff33609b56b'
assert (metadata/'train_metadata_verified.json').is_file()
sha=hashlib.file_digest((metadata/'train.csv').open('rb'),'sha256').hexdigest()
assert sha=='e227f37faf2102d97d10a60b0c78658e896e783b53081d0ca08eb73acdd10206'
registry=load_json(metadata/'source_files.json')
assert registry['revision']=='cff33609b56b54d8743b7ee7a416eb8433e9a681'
assert len([r for r in registry['files'] if r['rfilename'].startswith('images/train/')])==98
labels,rows,support,data=load_prepared(source/'artifacts/visual_split')
assert len(labels)==124 and data['split_counts']['test']==7504 and all(int(s['train'])>0 for s in support)
proof=verify_sources(root/'runs/streetclip_lora_rerank_20261113_185850',
 root/'runs/streetclip_extensions_20261112_141508/adapt_selected',labels,rows,data)
assert (root/'data/external_osv5m_cff33609b56b/extraction_inventory.csv').is_file()
print(json.dumps({'metadata_sha256':sha,'source_model_proof':proof,'labels':len(labels),'split_counts':data['split_counts']}))
'''
    preflight=remote_python(f'''
import subprocess,json
from pathlib import Path
root=Path({REMOTE_ROOT!r});source=Path({source!r})
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{validation_code!r},str(root),str(source)],
 cwd=source,capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stdout+r.stderr)
print(r.stdout.strip().splitlines()[-1])
''',timeout=240)
    info={'stamp':stamp,**setup,'verified':preflight,'submitted':False,
          'source_archive_sha256':uploaded['sha256'],'baseline_external_job':repair['evaluation_job'],
          'train_cap_per_country':1000,'val_cap_per_country':150,'seeds':[406,407,408],'replaces_jobs':replaces}
    receipt.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'training_inputs_verified','metadata_sha256':preflight['metadata_sha256'],
                      'labels':preflight['labels'],'split_counts':preflight['split_counts']}),flush=True)
    submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,re,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
record=root/'logs'/('osv_adapt_'+{stamp!r}+'.submission.json')
prepared=root/'runs'/('osv_adapt_prepare_'+{stamp!r})
images=root/'data'/('osv_adapt_images_'+{stamp!r})
output=root/'runs'/('osv_adapt_'+{stamp!r})
qos=subprocess.check_output(['sacctmgr','show','qos','name=mig2-35','format=MaxTRESPJ','-Pn'],text=True)
limits=dict(item.split('=',1) for item in qos.strip().strip('|').split(',') if '=' in item)
def memory_mb(value):
 match=re.fullmatch(r'(\\d+)([KMGTP]?)',value.upper())
 if not match:raise ValueError('Unexpected Slurm memory limit '+value)
 return int(match[1])*{{'K':1/1024,'M':1,'':1,'G':1024,'T':1024**2,'P':1024**3}}[match[2]]
max_memory=memory_mb(limits['mem'])
for name in ('prepare_osv_adapt_cpu.sbatch','train_osv_adapt_35gb.sbatch','summarize_osv_adapt_cpu.sbatch'):
 script=(source/'hpc'/name).read_text()
 memory=re.search(r'^#SBATCH --mem=(\\S+)',script,re.M)[1]
 cpus=int(re.search(r'^#SBATCH --cpus-per-task=(\\d+)',script,re.M)[1])
 assert memory_mb(memory)<=max_memory and cpus<=int(limits['cpu']),(name,limits)
env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_OSV_ADAPT_PREPARED={{prepared}},GEO_OSV_ADAPT_IMAGES={{images}},GEO_OSV_ADAPT_OUTPUT={{output}},GEO_OSV_BASELINE_EXTERNAL='+{repair['evaluation_output']!r}
def command(stage,script,extra=None):
 log=str(root/'logs'/('osv_adapt_'+stage+'_'+{stamp!r}+'_%A_%a'))
 return ['sbatch','--parsable','--job-name=phucdt_osv_'+stage,'--export',env,
         '--output='+log+'.out','--error='+log+'.err',*(extra or []),str(source/'hpc'/script)]
def check(command):
 r=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True)
 if r.returncode:raise RuntimeError(r.stderr+r.stdout)
 return r.stderr.strip()+r.stdout.strip()
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 state=json.loads(record.read_text()) if record.exists() else {{'source':str(source),'output':str(output),
  'prepared':str(prepared),'images':str(images),'baseline_external':{repair['evaluation_output']!r},
  'baseline_external_job':{repair['evaluation_job']!r},'jobs':{{}},'slurm_validation':{{}},
  'replaces_jobs':{replaces!r},'qos_limits_verified':limits}}
 def commit():
  temporary=record.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\\n');temporary.replace(record)
 for name,script in [('prepare','prepare_osv_adapt_cpu.sbatch'),('train','train_osv_adapt_35gb.sbatch'),('summary','summarize_osv_adapt_cpu.sbatch')]:
  state['slurm_validation'][name]=check(command(name,script))
 commit()
 stages=[('prepare','prepare_osv_adapt_cpu.sbatch'),('train','train_osv_adapt_35gb.sbatch'),('summary','summarize_osv_adapt_cpu.sbatch')]
 for name,script in stages:
  if name in state['jobs']:continue
  extra=[]
  if name=='train':extra=['--dependency=afterok:'+state['jobs']['prepare']+':'+{repair['evaluation_job']!r},'--kill-on-invalid-dep=yes']
  elif name=='summary':extra=['--dependency=afterok:'+state['jobs']['train'],'--kill-on-invalid-dep=yes']
  cmd=command(name,script,extra);check(cmd)
  r=subprocess.run(cmd,capture_output=True,text=True,check=True)
  job=r.stdout.strip().split(';')[0];assert job.isdigit(),r.stdout
  state['jobs'][name]=job;commit()
 state['submitted']=True;state['submission_record']=str(record);commit()
 # Submission receipts are enough; do not poll running jobs.
 print(json.dumps(state))
''',timeout=120)
    info.update(submitted)
    receipt.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'submitted',**submitted}),flush=True)


if __name__=='__main__':main()
