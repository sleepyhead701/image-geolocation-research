"""Build an immutable CLAHE pair snapshot, preflight on CPU, then optionally submit."""
import argparse
import json
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', required=True); parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}_\d{6}', args.stamp): raise ValueError('Use YYYYMMDD_HHMMSS')
    name = 'fulltrain_clahe_pair_'+args.stamp
    source = REMOTE_ROOT+'/projects/'+name; output = REMOTE_ROOT+'/runs/'+name
    local = ROOT/'artifacts'/name; local.mkdir(parents=True, exist_ok=True)
    old = json.loads((ROOT/'artifacts/fulltrain_dense_20261211_preflight.json').read_text())
    uniform = json.loads((ROOT/'artifacts/fulltrain_clahe_20261212_preflight.json').read_text())
    uniform_run = REMOTE_ROOT+'/runs/fulltrain_dense_pair_20261211_204500/uniform_dense'
    expected = {str(s): {k:v for k,v in uniform['uniform'][str(s)].items() if k != 'selection'} for s in [406,407,408]}
    request = {'pair_id': name, 'root': REMOTE_ROOT, 'base_run': old['base_run'],
        'uniform_run': uniform_run, 'expected_uniform': expected, 'expected_inputs': old['expected_inputs'],
        'prepared': source+'/artifacts/streetclip_visual_split_20261110',
        'models_root': REMOTE_ROOT+'/models/foundation_v3', 'output_root': output,
        'previous_job_id': '369707', 'batch_size': 4, 'workers': 4,
        'authorization': 'Explicit user request on 2026-12-12: (3) 65.29% + CLAHE, then (4) uniform dense + CLAHE. Exactly two jobs; one MIG 35GB at a time, at least 4h GPU-free between them, 20h walltime each, no automatic additional jobs or requeue.',
        'protocol': 'Frozen full-train encoder/global head/original four-crop reranker. Stage 3 trains only a CLAHE auxiliary head. Stage 4 reuses that head and the completed uniform head; fixed 7x7 validation-only fusion weights, all seeds sealed before test.',
        'cache_storage': 'Node-local temporary float32 image features; persistent small validation/test CLAHE class-score matrices for stage-4 reuse.'}
    request_path = local/'deployment_request.json'
    request_path.write_text(json.dumps(request, indent=2)+'\n', encoding='utf-8')
    names = ['geofusion/fulltrain_clahe_study.py', 'geofusion/fulltrain_clahe_schedule.py',
             'geofusion/streetclip_clahe.py', 'hpc/prepare_fulltrain_clahe_pair_remote.py',
             'hpc/prepare_fulltrain_dense_pair_remote.py', 'tests/test_fulltrain_clahe.py',
             'tests/test_fulltrain_dense.py', 'tests/test_fulltrain_dense_schedule.py',
             'tests/test_streetclip_clahe_recovery.py', 'tests/test_streetclip_crop_experiments.py']
    files = {n:ROOT/n for n in names}; files['deployment_request.json'] = request_path
    checksums = {n:digest(p) for n,p in files.items()}
    parent = REMOTE_ROOT+'/projects/fulltrain_dense_pair_20261211_204500'
    if not (local/'prepared.json').exists():
        archive = local/'overlay.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for n,p in files.items(): tar.add(p, arcname=n, recursive=False)
        uploaded = upload(archive, REMOTE_ROOT+'/tmp/'+name+'.tar.gz')
        code = f'''
import hashlib,json,shutil,subprocess,tarfile,os
from pathlib import Path
root=Path({REMOTE_ROOT!r});source=Path({source!r});parent=Path({parent!r});expected={checksums!r}
assert source.resolve().is_relative_to(root/'projects')
if not source.exists():
 source.mkdir()
 for folder in ['geofusion','geobaseline']:
  shutil.copytree(parent/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copytree(parent/'artifacts/streetclip_visual_split_20261110',source/'artifacts/streetclip_visual_split_20261110')
 (source/'tests').mkdir();(source/'hpc').mkdir()
 with tarfile.open({uploaded['path']!r}) as tar:
  assert {{m.name for m in tar.getmembers()}}==set(expected)
  assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
  tar.extractall(source,filter='data')
for n,wanted in expected.items():
 with (source/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted,n
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_fulltrain_clahe_pair_remote.py')],cwd=source,env=env,capture_output=True,text=True,timeout=660)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        prepared = remote_python(code, timeout=700)
        (local/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'stage': 'prepared', **prepared}), flush=True)
    if args.submit:
        code = f'''
import json,subprocess,os
from pathlib import Path
source=Path({source!r});root=Path({REMOTE_ROOT!r})
env=dict(os.environ,PYTHONPATH=str(source)+':'+str(root/'envs/lt_soups_deps_20261201'),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
env.pop('CUDA_VISIBLE_DEVICES',None)
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),str(source/'hpc/prepare_fulltrain_clahe_pair_remote.py'),'--submit'],cwd=source,env=env,capture_output=True,text=True,timeout=180)
if r.returncode:raise RuntimeError(r.stdout+'\\n'+r.stderr)
print(r.stdout.strip().splitlines()[-1])
'''
        receipt = remote_python(code, timeout=210)
        (local/'deployment.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'stage': 'submitted', **receipt}), flush=True)


if __name__ == '__main__': main()
