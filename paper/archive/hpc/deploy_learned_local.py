"""Deploy the authorized remaining E6--E10 work and OSV subset replication."""
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    p.add_argument('--submit',action='store_true');a=p.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}',a.stamp):raise ValueError('Use YYYYMMDD_HHMMSS')
    name='learned_local_'+a.stamp;source=REMOTE_ROOT+'/projects/'+name;output=REMOTE_ROOT+'/runs/'+name
    local=ROOT/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    geo=json.loads((ROOT/'artifacts/discriminative_local_20261213_154254/deployment_request.json').read_text())
    geo['prepared']=source+'/artifacts/streetclip_visual_split_20261110'
    geo['frozen_baseline']=source+'/frozen_baseline.json'
    geo['authorization']='Input provenance from phase 1; the outer learned-local study authorization governs this new job.'
    osv=json.loads((ROOT/'artifacts/osv_pretrained_deployment.json').read_text())
    request={'study_id':name,'root':REMOTE_ROOT,'output_root':output,'geoguessr':geo,
             'osv':{'base_run':osv['output'],'prepared':osv['prepared'],
                    'native_model':REMOTE_ROOT+'/models/foundation_v3/streetclip_e3561ba2ad9b'},
             'epochs':30,'patience':8,'batch_size':256,'eval_batch_size':256,
             'learning_rate':.001,'train_gamma':1.,'tau':.5,
             'coefficient_grid':[0.,.125,.25,.5,.75,1.,1.5],
             'temperature_grid':[.1,.2,.5,1.,2.,5.,10.,25.],
             'selective_thresholds':[0.,.1,.25,.5,1.,2.,4.,8.],
             'authorization':'Original user research request covers E0-E10 and OSV verification. User explicitly challenged the incomplete E0-E5-only execution on 2026-12-14. Complete the remaining learned-gate ablations and OSV verification in one sequential MIG 35GB job. The previous agent-imposed one-CPU-job interpretation was not a user cancellation of phase 2.',
             'scope_limits':{'encoder_or_classifier_training':False,'one_gpu_job':True,
                             'osv_subset_only':True,'osv_full_5m':False,'osv_dense_beta':0,
                             'osv_legacy_views_preserved':True,'automatic_extra_jobs':False}}
    request_path=local/'deployment_request.json'
    if request_path.exists() and json.loads(request_path.read_text())!=request:
        raise ValueError('An immutable deployment request already differs')
    request_path.write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    files={p.relative_to(ROOT).as_posix():p for folder in ('geofusion','geobaseline') for p in (ROOT/folder).glob('*.py')}
    for n in ['hpc/prepare_learned_local_remote.py','hpc/prepare_fulltrain_dense_pair_remote.py',
              'tests/test_learned_local_evidence.py','tests/test_discriminative_local.py','tests/test_candidate_study.py',
              'research/discriminative_local_phase2_20261214.txt','research/discriminative_local_evidence_20261213.txt']:
        files[n]=ROOT/n
    files.update({'deployment_request.json':request_path,'frozen_baseline.json':ROOT/'configs/current_best_baseline.json'})
    expected={n:digest(path) for n,path in files.items()}
    if not (local/'prepared.json').exists():
        archive=local/'source.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for n,path in files.items():tar.add(path,arcname=n,recursive=False)
        asset=upload(archive,REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
        payload=local/'setup_payload.json'
        payload.write_text(json.dumps({'expected':expected}),encoding='utf-8')
        code=f'''
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tarfile
root=Path({REMOTE_ROOT!r});source=Path({source!r});expected=json.load(sys.stdin)['expected']
if not source.exists():
 source.mkdir()
 old=root/'projects/discriminative_local_20261213_154254/artifacts/streetclip_visual_split_20261110'
 shutil.copytree(old,source/'artifacts/streetclip_visual_split_20261110')
 with tarfile.open({asset['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
for n,wanted in expected.items():
 with (source/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,n
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),
         CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
         OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_learned_local_remote.py')],
                 cwd=source,env=env,capture_output=True,text=True,timeout=900)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        with payload.open('rb') as stream:
            receipt=remote_python(code,stdin=stream,timeout=940)
        (local/'prepared.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'prepared',**receipt}),flush=True)
    if a.submit:
        code=f'''
from pathlib import Path
import json,os,subprocess
root=Path({REMOTE_ROOT!r});source=Path({source!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),
         CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_learned_local_remote.py'),'--submit'],
                 cwd=source,env=env,capture_output=True,text=True,timeout=150)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        receipt=remote_python(code,timeout=180)
        (local/'deployment.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'stage':'submitted',**receipt}),flush=True)


if __name__=='__main__':main()
