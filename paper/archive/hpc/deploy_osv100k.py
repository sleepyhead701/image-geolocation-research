"""Deploy and submit the exact 100k/10k/10k OSV-only experiment."""
from datetime import datetime
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest,SSH

# The login node can be slow to return its SSH banner while other jobs start.
SSH[:]=[value.replace('ConnectTimeout=8','ConnectTimeout=25') for value in SSH]

FILES=['geofusion/osv_100k_data.py','geofusion/osv_100k_train.py','geofusion/osv_adapt.py',
       'geofusion/osv_spatial_data.py','geofusion/osv_range_zip.py','geofusion/external_dedup.py',
       'tests/test_osv_100k.py','tests/test_osv_adapt.py','tests/test_external_geolocation.py',
       'tests/test_external_evaluate.py','tests/test_streetclip_lora_rerank.py',
       'hpc/prepare_osv100k_cpu.sbatch','hpc/train_osv100k_35gb.sbatch',
       'hpc/summarize_osv100k_cpu.sbatch','hpc/run_osv100k.sh']


def main():
    record=ROOT/'artifacts/osv100k_deployment.json'
    if record.exists() and json.loads(record.read_text(encoding='utf8')).get('submitted'):
        raise ValueError('This 100k experiment was already submitted; inspect the receipt')
    old=json.loads((ROOT/'artifacts/osv_adapt_deployment.json').read_text(encoding='utf8'))
    baseline=json.loads((ROOT/'artifacts/osv_preparation_repair.json').read_text(encoding='utf8'))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    temporary=ROOT/'tmp'/('osv100k_'+stamp);temporary.mkdir(parents=True)
    hashes={name:digest(ROOT/name) for name in FILES}
    archive=temporary/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in FILES:tar.add(ROOT/name,arcname=name,recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/osv100k_source_{stamp}.tar.gz')
    setup=remote_python(f'''
from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();original=Path({old['source']!r}).resolve()
source=root/'projects'/('geoguessr_osv100k_'+{stamp!r})
assert original.is_relative_to(root) and not source.exists()
source.mkdir()
inventory=json.loads((original/'snapshot_sha256.json').read_text())
for folder in ('geobaseline','geofusion','artifacts','hpc'):
 for path in (original/folder).rglob('*'):
  if not path.is_file() or '__pycache__' in path.parts:continue
  assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==inventory[path.relative_to(original).as_posix()],str(path)
 shutil.copytree(original/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{item.name for item in tar.getmembers()}}==set({hashes!r})
 assert all(item.isfile() and (source/item.name).resolve().is_relative_to(source) for item in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in {hashes!r}.items():assert hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()==sha,name
for name in ('prepare_osv100k_cpu.sbatch','train_osv100k_35gb.sbatch','summarize_osv100k_cpu.sbatch','run_osv100k.sh'):
 subprocess.run(['bash','-n',str(source/'hpc'/name)],check=True)
tests=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q',
 'tests/test_osv_100k.py','tests/test_osv_adapt.py','tests/test_external_geolocation.py',
 'tests/test_external_evaluate.py','tests/test_streetclip_lora_rerank.py',
 '--basetemp',str(root/'tmp'/('osv100k_tests_'+{stamp!r}))],cwd=source,capture_output=True,text=True)
if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
snapshot={{p.relative_to(source).as_posix():hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='snapshot_sha256.json'}}
(source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2)+chr(10))
print(json.dumps({{'source':str(source),'tests':tests.stdout.strip(),'verified_source_files':len(snapshot)}}))
''',timeout=240)
    print(json.dumps({'stage':'snapshot_verified',**setup}),flush=True)
    source=setup['source']
    validation_code='''
from pathlib import Path
import hashlib,json,sys
from geobaseline.io import load_prepared,load_json,read_csv
from geofusion.osv_100k_data import balanced_exact
from geofusion.osv_100k_train import baseline_subset,TRAIN_CONFIG
from geofusion.streetclip_xai_rerank import verify_sources
root=Path(sys.argv[1]);source=Path(sys.argv[2]);baseline=Path(sys.argv[3])
metadata=root/'data/osv_train_adapt_cff33609b56b'
sha=hashlib.file_digest((metadata/'train.csv').open('rb'),'sha256').hexdigest()
assert sha=='e227f37faf2102d97d10a60b0c78658e896e783b53081d0ca08eb73acdd10206'
labels,rows,support,data=load_prepared(source/'artifacts/visual_split')
assert len(labels)==124
proof=verify_sources(root/'runs/streetclip_lora_rerank_20261113_185850',
 root/'runs/streetclip_extensions_20261112_141508/adapt_selected',labels,rows,data)
complete=load_json(baseline/'complete.json')
assert not complete['trained_any_parameters'] and complete['original_inputs_unchanged']
assert complete['plan']['model_inputs']==proof
coverage=load_json(baseline/'external_final_coverage.json')
assert hashlib.file_digest((baseline/'external_final_manifest.csv').open('rb'),'sha256').hexdigest()==coverage['final_manifest_sha256']
selected=balanced_exact(read_csv(baseline/'external_final_manifest.csv'),10000,'osv100k-test-406')
assert len(selected)==10000
for seed in (406,407,408):
 records=baseline_subset(baseline/f'seed_{seed}/predictions.jsonl',selected)
 assert len(records)==10000
print(json.dumps({'metadata_sha256':sha,'initial_model_proof':proof,'test_images':len(selected),
 'test_labels':len({r['label'] for r in selected}),'baseline_predictions_complete_three_seeds':True,
 'train_config':TRAIN_CONFIG,'test_subset_sha256':hashlib.sha256(json.dumps([r['id'] for r in selected]).encode()).hexdigest()}))
'''
    verification=remote_python(f'''
from pathlib import Path
import subprocess,json
root=Path({REMOTE_ROOT!r});source=Path({source!r})
result=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{validation_code!r},str(root),str(source),{baseline['evaluation_output']!r}],
 cwd=source,capture_output=True,text=True)
if result.returncode:raise RuntimeError(result.stdout+result.stderr)
print(result.stdout.strip().splitlines()[-1])
''',timeout=240)
    info={'stamp':stamp,**setup,'verified_inputs':verification,'submitted':False,
          'train_images':100000,'validation_images':10000,'test_images':10000,
          'old_train_replay_images':0,'seeds':[406,407,408],'gpu':'H200 MIG 2g.35gb',
          'initial_model':'Exact LoRA672 + rerank 64.32% system; warm start',
          'selection':'OSV spatial validation only','source_archive_sha256':uploaded['sha256']}
    record.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'real_inputs_verified','test_images':verification['test_images'],
                      'test_labels':verification['test_labels'],'baseline_predictions_complete':True}),flush=True)
    submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
data=root/'runs'/('osv100k_data_'+{stamp!r})
images=root/'data'/('osv100k_images_'+{stamp!r})
output=root/'runs'/('osv100k_'+{stamp!r})
receipt=root/'logs'/('osv100k_'+{stamp!r}+'.submission.json')
qos=subprocess.check_output(['sacctmgr','show','qos','name=mig2-35','format=MaxTRESPJ%200','-Pn'],text=True)
limits=dict(value.split('=',1) for value in qos.strip().strip('|').split(',') if '=' in value)
def memory_mb(value):
 value=value.upper();suffix=value[-1] if value[-1].isalpha() else ''
 return float(value[:-1] if suffix else value)*{{'':1,'M':1,'G':1024,'T':1024**2,'K':1/1024}}[suffix]
scripts={{'prepare':'prepare_osv100k_cpu.sbatch','train':'train_osv100k_35gb.sbatch','summary':'summarize_osv100k_cpu.sbatch'}}
for name in scripts.values():
 headers=dict(line.removeprefix('#SBATCH --').split('=',1) for line in (source/'hpc'/name).read_text().splitlines()
              if line.startswith('#SBATCH --') and '=' in line)
 assert memory_mb(headers['mem'])<=memory_mb(limits['mem']) and int(headers['cpus-per-task'])<=int(limits['cpu']),(name,limits)
env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_OSV100K_DATA={{data}},GEO_OSV100K_IMAGES={{images}},GEO_OSV100K_OUTPUT={{output}},GEO_OSV_BASELINE_EXTERNAL='+{baseline['evaluation_output']!r}
def command(stage,dependency=None):
 log=str(root/'logs'/('osv100k_'+stage+'_'+{stamp!r}+'_%A_%a'))
 options=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes'] if dependency else []
 return ['sbatch','--parsable','--job-name=phucdt_osv100k_'+stage,'--export',env,
         '--output='+log+'.out','--error='+log+'.err',*options,str(source/'hpc'/scripts[stage])]
def check(cmd):
 result=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
 if result.returncode:raise RuntimeError(result.stderr+result.stdout)
 return result.stderr.strip()+result.stdout.strip()
with receipt.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 state=json.loads(receipt.read_text()) if receipt.exists() else {{'source':str(source),'output':str(output),
  'prepared':str(data),'images':str(images),'baseline_external':{baseline['evaluation_output']!r},
  'jobs':{{}},'qos_limits_verified':limits,'slurm_preflight':{{}}}}
 def commit():
  temporary=receipt.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+chr(10));temporary.replace(receipt)
 for stage in scripts:state['slurm_preflight'][stage]=check(command(stage))
 commit()
 for stage in ('prepare','train','summary'):
  if stage in state['jobs']:continue
  dependency=state['jobs']['prepare'] if stage=='train' else state['jobs']['train'] if stage=='summary' else None
  cmd=command(stage,dependency);check(cmd)
  result=subprocess.run(cmd,capture_output=True,text=True,check=True)
  job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
  state['jobs'][stage]=job;commit()
 state['submitted']=True;state['submission_record']=str(receipt);commit()
 print(json.dumps(state))
''',timeout=120)
    info.update(submitted)
    record.write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'stage':'submitted',**submitted}),flush=True)


if __name__=='__main__':main()
