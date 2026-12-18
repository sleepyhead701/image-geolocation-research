"""Download a self-contained, allowlisted export of the completed HPC run."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

LOCAL = Path('F:/geoguessr/output/results/job_10312')
LOCAL.mkdir(parents=True, exist_ok=True)
REMOTE_SCRIPT = r'''
from pathlib import Path
import datetime, hashlib, json, subprocess, zipfile
root = Path('/datastore/binhvp/phucdt').resolve()
project = root/'projects/geoguessr'
files = {}
def add_tree(relative, suffix=None):
    base = root/relative
    if not base.exists():
        raise FileNotFoundError(base)
    for p in sorted(base.rglob('*')):
        if p.is_file() and (suffix is None or p.suffix in suffix):
            if p.is_symlink() or not p.resolve().is_relative_to(root):
                raise ValueError('Out-of-scope or symlink path')
            files[p.relative_to(root).as_posix()] = p
def add_file(relative):
    p=root/relative
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):
        raise ValueError('Missing or unsafe export file: '+relative)
    files[relative]=p
for relative in ['runs/fusion_v1', 'runs/sign_detector', 'runs/sign_detector_validation',
                 'projects/geoguessr/artifacts/baseline124']:
    add_tree(relative)
for relative in ['projects/geoguessr/geofusion', 'projects/geoguessr/geobaseline']:
    add_tree(relative, {'.py'})
for relative in ['data/fusion_features_v1/features.npz', 'data/fusion_features_v1/features.json',
                 'logs/geofusion_10312.out', 'logs/geofusion_10312.err',
                 'projects/geoguessr/configs/fusion_hpc.json',
                 'projects/geoguessr/requirements-fusion.txt',
                 'projects/geoguessr/requirements.txt',
                 'projects/geoguessr/pyproject.toml',
                 'projects/geoguessr/hpc/environment.sh',
                 'projects/geoguessr/hpc/train_full.sbatch',
                 'projects/geoguessr/hpc/train_full_35gb.sbatch']:
    add_file(relative)
metrics=json.loads((root/'runs/fusion_v1/test/metrics.json').read_text())
digest=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
if digest(root/'runs/fusion_v1/best.pt') != metrics['best_checkpoint_sha256']:
    raise ValueError('Best checkpoint differs from evaluated checkpoint')
provenance=json.loads((root/'runs/fusion_v1/features_provenance.json').read_text())
if digest(root/'runs/sign_detector/weights/best.pt') != provenance['spec']['detector_sha256']:
    raise ValueError('Detector checkpoint differs from feature extraction detector')
sacct=subprocess.run(['sacct','-j','10312','-P','--format=JobIDRaw,JobName,State,ExitCode,Start,End,Elapsed,NodeList,ReqTRES'],
                     capture_output=True,text=True,check=True).stdout
freeze=subprocess.run([str(root/'envs/fusion/bin/python'),'-m','pip','freeze'],
                      capture_output=True,text=True,check=True).stdout
directory=root/'exports'
directory.mkdir(exist_ok=True)
archive=directory/'GeoFusion_Job10312_HPC_results.zip'
checksums={}
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
    for name,p in sorted(files.items()):
        checksums[name]=digest(p)
        z.write(p,name)
    extras={
        'metadata/slurm_sacct.txt':sacct,
        'metadata/environment-freeze.txt':freeze,
        'metadata/export.json':json.dumps({
            'job_id':'10312','exported_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'server_root':str(root),'raw_images_included':False,
            'environment_note':'Python package versions are recorded; the Linux virtualenv itself is not copied.',
            'best_checkpoint_sha256':metrics['best_checkpoint_sha256'],
            'purpose':'Completed training run, inference weights, evaluation evidence and feature cache.'
        },ensure_ascii=False,indent=2)+'\n'
    }
    for name,value in extras.items():
        payload=value.encode('utf-8')
        z.writestr(name,payload)
        checksums[name]=hashlib.sha256(payload).hexdigest()
    z.writestr('SHA256SUMS.txt',''.join(value+'  '+name+'\n' for name,value in sorted(checksums.items())))
result={'remote_archive':str(archive),'bytes':archive.stat().st_size,
        'sha256':digest(archive),'file_count':len(checksums)+1,'sacct':sacct}
(directory/'GeoFusion_Job10312_HPC_results.export.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
'''
command = 'cd /datastore/binhvp/phucdt && source projects/geoguessr/hpc/environment.sh </dev/null && python3 -'
if '--download-only' in sys.argv:
    command='cd /datastore/binhvp/phucdt && cat exports/GeoFusion_Job10312_HPC_results.export.json'
result = subprocess.run(['ssh','-F','F:/geoguessr/hpc/ssh_config','-T','-o','BatchMode=yes',
                         '-o','ConnectTimeout=8','uit-hpc',command],
                        input=REMOTE_SCRIPT,text=True,capture_output=True,timeout=180)
if result.returncode:
    print(result.stdout)
    print(result.stderr,file=sys.stderr)
    raise SystemExit(result.returncode)
meta=json.loads(result.stdout) if '--download-only' in sys.argv else json.loads(result.stdout.strip().splitlines()[-1])
print(json.dumps(meta,indent=2),flush=True)
archive=LOCAL/'GeoFusion_Job10312_HPC_results.zip'
with archive.open('wb') as stream:
    subprocess.run(['ssh','-F','F:/geoguessr/hpc/ssh_config','-T','-o','BatchMode=yes',
                    '-o','ConnectTimeout=8','uit-hpc','cat '+meta['remote_archive']],
                   stdout=stream,check=True,timeout=600)
actual=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
assert actual==meta['sha256'],'Downloaded archive checksum mismatch'
destination=LOCAL/'HPC'
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        target=(destination/info.filename).resolve()
        assert target.is_relative_to(destination.resolve()),'Unsafe archive member'
    z.extractall(destination)
checks=0
for line in (destination/'SHA256SUMS.txt').read_text().splitlines():
    expected,name=line.split('  ',1)
    assert hashlib.file_digest((destination/name).open('rb'),'sha256').hexdigest()==expected,name
    checks+=1
meta.update({'local_archive':str(archive),'extracted_to':str(destination),'verified_files':checks})
(LOCAL/'download_verification.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
print(json.dumps(meta,indent=2),flush=True)
