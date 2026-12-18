"""Deploy one OSV-only best-settings job, waiting for the two retained Qwen jobs."""
from datetime import datetime
import json
from pathlib import Path
import tarfile
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest

TESTS=['tests/test_osv_best.py','tests/test_osv_pretrained.py','tests/test_osv_adapt.py',
       'tests/test_streetclip_xai_regions.py','tests/test_osv_100k.py']


def main():
    receipt=ROOT/'artifacts/osv_best_settings_deployment.json'
    if receipt.exists() and json.loads(receipt.read_text()).get('submitted'):
        raise ValueError('This user-authorized single OSV job was already submitted; do not duplicate it')
    old=json.loads((ROOT/'artifacts/osv_pretrained_deployment.json').read_text())
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');name='osv_best_settings_'+stamp
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    files=[p for folder in ('geobaseline','geofusion') for p in (ROOT/folder).glob('*.py')]
    files+=[ROOT/name for name in [*TESTS,'hpc/train_osv_best_35gb.sbatch','OSV_BEST_SETTINGS_20261122.md']]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    manifest=stage/'snapshot_sha256.json';manifest.write_text(json.dumps(hashes,indent=2))
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in hashes:tar.add(ROOT/rel,arcname=rel,recursive=False)
        tar.add(manifest,arcname='snapshot_sha256.json',recursive=False)
    asset=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
    payload={'name':name,'hashes':hashes,'asset':asset,'old':old,'tests':TESTS}
    payload_path=stage/'payload.json';payload_path.write_text(json.dumps(payload))
    with payload_path.open('rb') as stream:
        setup=remote_python('''
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
root=Path('/datastore/binhvp/DinhThienPhuc').resolve();payload=json.load(sys.stdin)
source=root/'projects'/payload['name'];output=root/'runs'/payload['name']
assert not source.exists() and not output.exists();source.mkdir();output.mkdir()
with tarfile.open(payload['asset']['path']) as tar:
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in payload['hashes'].items():
 with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
assert not list(source.rglob('*.pt')), 'No trained checkpoints may enter the source archive'
batch=source/'hpc/train_osv_best_35gb.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
py=str(root/'envs/foundation_v3/bin/python')
tested=subprocess.run([py,'-m','pytest','-q',*payload['tests']],cwd=source,capture_output=True,text=True)
(root/'logs'/(payload['name']+'_tests.txt')).write_text(tested.stdout+tested.stderr)
if tested.returncode:raise RuntimeError(tested.stdout+tested.stderr)
old=payload['old']
code="""import json
from pathlib import Path
from geobaseline.io import file_sha256,load_json
from geofusion.osv_pretrained_train import read_protocol
from geofusion.osv_best_train import validate_disjoint,source_proof,WARMUP,GLOBAL,LOCAL_CONFIG
from geofusion.osv_best_views import VIEW_SPEC
root=Path('/datastore/binhvp/DinhThienPhuc')
prepared=Path(PREPARED)
proof,labels,rows,test,support,counts=read_protocol(prepared)
validate_disjoint(rows,test)
native=root/'models/foundation_v3/streetclip_e3561ba2ad9b'
weights=load_json(native/'verified_weights.json')
assert weights['spec']['repo']=='geolocal/StreetCLIP' and weights['spec']['revision']=='e3561ba2ad9bf14c9efd6b0092607b8497efbfea'
for name,sha in weights['sha256'].items():assert file_sha256(native/name)==sha,name
reference=load_json(Path(REFERENCE)/'complete.json')
assert not reference['geoguessr_checkpoints_loaded']
assert reference['split_counts']=={'train':100000,'val':10000,'test':10000}
assert load_json(Path(REFERENCE)/'seed_406/initialization.json')['prepared_sha256']==file_sha256(prepared/'complete.json')
print(json.dumps({'split_counts':proof['split_counts'],'train_val_test_ids_disjoint':True,
 'prepared_sha256':file_sha256(prepared/'complete.json'),'test_sha256':proof['sha256']['test.csv'],
 'native_weights':weights,'geoguessr_checkpoints_loaded':False,'sources':source_proof(),
 'views':VIEW_SPEC,'warmup':WARMUP,'global_training':GLOBAL,'local_training':LOCAL_CONFIG}))
""".replace('PREPARED',repr(old['prepared'])).replace('REFERENCE',repr(old['output']))
verified=subprocess.run([py,'-c',code],cwd=source,capture_output=True,text=True,check=True)
proof=json.loads(verified.stdout.strip().splitlines()[-1])
(source/'predeployment_verification.json').write_text(json.dumps(proof,indent=2))
print(json.dumps({'source':str(source),'output':str(output),'tests':tested.stdout.strip(),
 'verification':proof,'prepared':old['prepared'],'images':old['images'],'reference_output':old['output']}))
''',stdin=stream,timeout=240)
    info={'stamp':stamp,'name':name,**setup,'submitted':False,'new_slurm_jobs':1,
        'seeds':[406,407,408],'variants':['global','e2_rerank','uniform_dense','xai_dense'],
        'primary_variant':'xai_dense','gpu':'H200 MIG 2g.35gb',
        'source_archive_sha256':asset['sha256'],'explicit_user_request_date':'2026-11-22'}
    receipt.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps({'stage':'verified','source':setup['source'],'tests':setup['tests']}),flush=True)
    submitted=remote_python(f'''
import fcntl,json,re,subprocess
from pathlib import Path
root=Path({REMOTE_ROOT!r});source=Path({setup['source']!r});output=Path({setup['output']!r})
record=root/'logs'/({name!r}+'.submission.json')
with record.with_suffix('.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():print(record.read_text());raise SystemExit(0)
 live=subprocess.check_output(['squeue','-h','-u','binhvp','-o','%i|%j|%T'],text=True)
 live={{p[0]:p[1:] for p in (row.split('|') for row in live.strip().splitlines())}}
 waiting=[]
 for job,name in [('91730','geo_qwen4_eva'),('91734','geo_qwen8_eva')]:
  if job in live:
   assert live[job][0]==name and live[job][1] in ('RUNNING','COMPLETING','PENDING'),(job,live[job])
   detail=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
   command=re.search(r'\\bCommand=(\\S+)',detail).group(1)
   assert Path(command).resolve().is_relative_to(root)
   waiting.append(job)
 dependency='afterany:'+':'.join(waiting) if waiting else None
 env=f'ALL,GEO_ROOT={{root}},GEO_CODE_DIR={{source}},GEO_OSV_BEST_OUTPUT={{output}},GEO_OSV100K_DATA='+{setup['prepared']!r}+',GEO_OSV100K_IMAGES='+{setup['images']!r}+',GEO_OSV_REFERENCE='+{setup['reference_output']!r}
 command=['sbatch','--parsable','--job-name=phucdt_osv_best','--export',env,
  f'--output={{root}}/logs/{name}_%j.out',f'--error={{root}}/logs/{name}_%j.err',
  *(['--dependency='+dependency,'--kill-on-invalid-dep=yes'] if dependency else []),
  str(source/'hpc/train_osv_best_35gb.sbatch')]
 probe=subprocess.run(command[:1]+['--test-only']+command[1:],capture_output=True,text=True)
 if probe.returncode:raise RuntimeError(probe.stdout+probe.stderr)
 job=subprocess.check_output(command,text=True).strip().split(';')[0];assert job.isdigit()
 result={{'job_id':job,'dependency':dependency,'wait_for_jobs':waiting,'output':str(output),
  'source':str(source),'new_slurm_jobs':1,'submitted':True,
  'log':str(root/f'logs/{name}_{{job}}.out'),'error_log':str(root/f'logs/{name}_{{job}}.err')}}
 record.write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
''',timeout=120)
    info.update(submitted);receipt.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps({'stage':'submitted',**submitted},indent=2))


if __name__=='__main__':main()
