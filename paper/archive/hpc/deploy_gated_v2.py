"""Deploy an immutable, hash-checked HPC snapshot and optionally submit its suite."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = '/datastore/binhvp/DinhThienPhuc'
SSH = ['ssh','-F',str(ROOT/'hpc/ssh_config'),'-T','-o','BatchMode=yes','-o','ConnectTimeout=8','uit-hpc']


def digest(path):
    return hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()


def remote_python(code, stdin=None, timeout=180):
    command = ('cd '+REMOTE_ROOT+' && source projects/geoguessr/hpc/environment.sh </dev/null && python3 -c '+shlex.quote(code))
    result = subprocess.run([*SSH,command],stdin=stdin,capture_output=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8',errors='replace')+'\n'+result.stdout.decode('utf-8',errors='replace'))
    output = result.stdout.decode('utf-8').strip()
    return json.loads(output.splitlines()[-1]) if output else {}


def upload(local,destination):
    expected = digest(local)
    code = f'''
from pathlib import Path
import hashlib,json,shutil,sys
root=Path({REMOTE_ROOT!r}).resolve(); p=Path({destination!r})
assert p.resolve().is_relative_to(root)
p.parent.mkdir(parents=True,exist_ok=True)
temporary=p.with_name(p.name+'.upload.tmp')
with temporary.open('wb') as f: shutil.copyfileobj(sys.stdin.buffer,f,1024*1024)
actual=hashlib.file_digest(temporary.open('rb'),'sha256').hexdigest()
assert actual=={expected!r}, 'Upload checksum differs'
if p.exists():
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==actual, 'Refusing to overwrite different bytes'
 temporary.unlink()
else: temporary.replace(p)
print(json.dumps({{'path':str(p),'sha256':actual,'bytes':p.stat().st_size}}))
'''
    with Path(local).open('rb') as stream:
        result=remote_python(code,stream,timeout=600)
    print(json.dumps({'stage':'uploaded',**result}),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',default=str(ROOT/'artifacts/baseline_627/best.pt'))
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    baseline=Path(args.baseline)
    baseline_sha=digest(baseline)
    if baseline_sha!='d4bcb2020b2afb8f5da9e3470fb1a1c811ac2a6eef63fc9be89f780fc40b8f60':
        raise ValueError('Expected the verified user-supplied bestpt.zip bytes')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    source=f'{REMOTE_ROOT}/projects/geoguessr_gated_v2_{stamp}'
    suite=f'{REMOTE_ROOT}/runs/gated_v2_{stamp}'
    checkpoint=f'{REMOTE_ROOT}/models/baseline_627_{baseline_sha[:8]}/best.pt'
    temporary=ROOT/'tmp/gated_deploy'/stamp
    temporary.mkdir(parents=True)
    files=[]
    for name in ['geobaseline','geofusion']:
        files.extend(sorted((ROOT/name).glob('*.py')))
    files.extend(sorted((ROOT/'artifacts/baseline124').iterdir()))
    files.extend(ROOT/name for name in ['configs/fusion_gated_v2.json','requirements.txt','requirements-fusion.txt',
        'pyproject.toml','hpc/train_gated_35gb.sbatch','hpc/environment.sh','FUSION_GATED_V2.md',
        'tests/test_residual_fusion.py','tests/test_fusion.py','scripts/verify_baseline_627.py'])
    inventory={p.relative_to(ROOT).as_posix():digest(p) for p in files if p.is_file()}
    manifest=temporary/'snapshot_sha256.json'
    manifest.write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf-8')
    archive=temporary/'source.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=5) as tar:
        for p in files:
            if p.is_file():tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
        tar.add(manifest,arcname='snapshot_sha256.json')
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/gated_source_{stamp}.tar.gz')
    upload(baseline,checkpoint)
    setup=f'''
from pathlib import Path
import hashlib,json,tarfile,subprocess
root=Path({REMOTE_ROOT!r}).resolve(); target=Path({source!r}); archive=Path({uploaded['path']!r})
assert target.resolve().is_relative_to(root) and archive.resolve().is_relative_to(root)
assert not target.exists(), 'Source snapshot already exists'
with tarfile.open(archive) as tar:
 for item in tar.getmembers():
  assert item.isfile() and (target/item.name).resolve().is_relative_to(target.resolve()), 'Unsafe archive member'
 target.mkdir(parents=True)
 tar.extractall(target,filter='data')
manifest=json.loads((target/'snapshot_sha256.json').read_text())
for name,expected in manifest.items():
 assert hashlib.file_digest((target/name).open('rb'),'sha256').hexdigest()==expected, name
script=target/'hpc/train_gated_35gb.sbatch'
subprocess.run(['bash','-n',str(script)],check=True)
for p in (target/'geofusion').glob('residual*.py'):
 compile(p.read_text(),str(p),'exec')
verified=subprocess.run([str(root/'envs/fusion/bin/python'),str(target/'scripts/verify_baseline_627.py'),
 '--source',{checkpoint!r},'--prepared',str(target/'artifacts/baseline124'),
 '--output',str(Path({checkpoint!r}).parent)],capture_output=True,text=True,check=True)
print(json.dumps({{'source':str(target),'suite':{suite!r},'verified_source_files':len(manifest),
 'baseline_verification':json.loads(verified.stdout)}}))
'''
    deployed=remote_python(setup,timeout=90)
    env=f'ALL,GEO_CODE_DIR={source},GEO_SUITE_DIR={suite},GEO_BASELINE={checkpoint}'
    batch=f'{source}/hpc/train_gated_35gb.sbatch'
    preflight=remote_python(f'''
import subprocess,json
r=subprocess.run(['sbatch','--test-only','--qos=mig2-35','--export',{env!r},{batch!r}],capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stderr+r.stdout)
print(json.dumps({{'passed':True,'details':r.stderr+r.stdout}}))
''')
    info={'stamp':stamp,**deployed,'baseline':checkpoint,'baseline_sha256':baseline_sha,
          'source_archive_sha256':uploaded['sha256'],'slurm_preflight':preflight,'submitted':False}
    (ROOT/'artifacts/gated_v2_deployment.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'stage':'deployment_verified',**info}),flush=True)
    if args.submit:
        submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,subprocess
root=Path({REMOTE_ROOT!r}); record=root/'logs/gated_v2_{stamp}.submission.json'
with (root/'logs/gated_v2_{stamp}.submit.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():
  value=json.loads(record.read_text())
 else:
  r=subprocess.run(['sbatch','--parsable','--qos=mig2-35','--export',{env!r},{batch!r}],capture_output=True,text=True,check=True)
  job=r.stdout.strip().split(';')[0]; assert job.isdigit(),r.stdout
  value={{'job_id':job,'source':{source!r},'suite':{suite!r},'baseline':{checkpoint!r},
   'log_out':str(root/f'logs/gated_v2_{{job}}.out'),'log_err':str(root/f'logs/gated_v2_{{job}}.err')}}
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\\n');temp.replace(record)
  (root/'logs/gated_v2_latest.json').write_text(json.dumps(value,indent=2)+'\\n')
 q=subprocess.run(['squeue','-h','-j',value['job_id'],'-o','%i|%T|%M|%R'],capture_output=True,text=True,check=True)
 value['queue']=q.stdout.strip()
 print(json.dumps(value))
''')
        info.update(submitted=True,**submitted)
        (ROOT/'artifacts/gated_v2_deployment.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
        (ROOT/'output').mkdir(exist_ok=True)
        guide=f'''# Gated Fusion v2 - Job {info['job_id']}

Code snapshot: `{source}`
Baseline: `{checkpoint}`
Kết quả: `{suite}`

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
squeue -j {info['job_id']} -o '%.12i %.16j %.12T %.12M %R'
tail -n 80 -f {info['log_out']}
cat {suite}/status.json
```

Thoát `tail` bằng Ctrl+C chỉ dừng theo dõi, không dừng job Slurm.

Kiểm tra hoàn tất:

```bash
sacct -j {info['job_id']} --format=JobID,State,ExitCode,Elapsed
cat {suite}/complete.json
cat {suite}/test_mean_std.csv
```

Resume sau khi job trước đã dừng (không chạy đồng thời):

```bash
sbatch --qos=mig2-35 --export='{env}' {batch}
```

Suite tự phục hồi cache/run từ checkpoint, không thay đổi `fusion_v1`.
Số liệu chính: `baseline_reference/test/metrics.json`, `validation_summary.csv`,
`test_summary.csv`, `test_mean_std.csv`. Chọn checkpoint đầy đủ qua
`selected_full_fusion_by_validation.json`. Mỗi cấu hình 3 seed; mean/std được
ghi sau khi toàn bộ train và các test cố định hoàn tất.
'''
        (ROOT/'output/gated_v2_run.md').write_text(guide,encoding='utf-8')
        print(json.dumps({'stage':'submitted',**info}),flush=True)


if __name__=='__main__':
    main()
