"""Deploy an isolated checksum-verified snapshot, then submit the 35GB MIG suite."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT,REMOTE_ROOT,digest,remote_python,upload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit',action='store_true')
    parser.add_argument('--stamp',default=datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    args=parser.parse_args();stamp=args.stamp
    if not all(c.isdigit() or c=='_' for c in stamp):raise ValueError('Invalid snapshot stamp')
    source=f'{REMOTE_ROOT}/projects/geoguessr_foundation_v3_{stamp}'
    suite=f'{REMOTE_ROOT}/runs/foundation_v3_{stamp}'
    temporary=ROOT/'tmp/foundation_deploy'/stamp;temporary.mkdir(parents=True,exist_ok=True)
    files=[]
    for name in ['geobaseline','geofusion']:files.extend(sorted((ROOT/name).glob('*.py')))
    files.extend(sorted(p for p in (ROOT/'artifacts/baseline124').iterdir() if p.is_file()))
    files.extend(ROOT/name for name in ['configs/foundation_v3.json','requirements.txt',
        'requirements-fusion.txt','requirements-foundation.txt','pyproject.toml','FOUNDATION_V3.md',
        'hpc/train_foundation_35gb.sbatch','hpc/environment.sh','hpc/bootstrap_foundation.sh',
        'tests/test_foundation.py'])
    inventory={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    manifest=temporary/'snapshot_sha256.json';manifest.write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf-8')
    archive=temporary/'source.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=5) as tar:
        for p in files:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
        tar.add(manifest,arcname='snapshot_sha256.json')
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/foundation_source_{stamp}.tar.gz')
    deployed=remote_python(f'''
from pathlib import Path
import hashlib,json,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();target=Path({source!r});archive=Path({uploaded['path']!r})
assert target.resolve().is_relative_to(root) and archive.resolve().is_relative_to(root)
if not target.exists():
 with tarfile.open(archive) as tar:
  for member in tar.getmembers():
   assert member.isfile() and (target/member.name).resolve().is_relative_to(target.resolve())
  target.mkdir(parents=True)
  tar.extractall(target,filter='data')
inventory=json.loads((target/'snapshot_sha256.json').read_text())
assert inventory=={inventory!r}
for name,expected in inventory.items():
 assert hashlib.file_digest((target/name).open('rb'),'sha256').hexdigest()==expected,name
script=target/'hpc/train_foundation_35gb.sbatch'
subprocess.run(['bash','-n',str(script)],check=True)
for directory in ['geobaseline','geofusion']:
 for p in (target/directory).glob('*.py'):compile(p.read_text(),str(p),'exec')
python=str(root/'envs/foundation_v3/bin/python')
r=subprocess.run([python,'-m','pytest','tests/test_foundation.py','-q'],cwd=target,
 capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stdout+r.stderr)
print(json.dumps({{'source':str(target),'suite':{suite!r},'verified_source_files':len(inventory),
 'remote_tests':r.stdout.strip()}}))
''',timeout=180)
    env=f'ALL,GEO_CODE_DIR={source},GEO_SUITE_DIR={suite}'
    batch=f'{source}/hpc/train_foundation_35gb.sbatch'
    preflight=remote_python(f'''
import subprocess,json
r=subprocess.run(['sbatch','--test-only','--qos=mig2-35','--export',{env!r},{batch!r}],capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stderr+r.stdout)
print(json.dumps({{'passed':True,'details':r.stderr+r.stdout}}))
''')
    info={'stamp':stamp,**deployed,'source_archive_sha256':uploaded['sha256'],
          'slurm_preflight':preflight,'submitted':False}
    record=ROOT/'artifacts/foundation_v3_deployment.json'
    record.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'stage':'deployment_verified',**info}),flush=True)
    if not args.submit:return
    submitted=remote_python(f'''
from pathlib import Path
import fcntl,json,subprocess
root=Path({REMOTE_ROOT!r});record=root/'logs/foundation_v3_{stamp}.submission.json'
with (root/'logs/foundation_v3_{stamp}.submit.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if record.exists():value=json.loads(record.read_text())
 else:
  r=subprocess.run(['sbatch','--parsable','--qos=mig2-35','--export',{env!r},{batch!r}],capture_output=True,text=True,check=True)
  job=r.stdout.strip().split(';')[0];assert job.isdigit(),r.stdout
  value={{'job_id':job,'source':{source!r},'suite':{suite!r},
   'log_out':str(root/f'logs/foundation_v3_{{job}}.out'),'log_err':str(root/f'logs/foundation_v3_{{job}}.err')}}
  temp=record.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\\n');temp.replace(record)
  (root/'logs/foundation_v3_latest.json').write_text(json.dumps(value,indent=2)+'\\n')
 q=subprocess.run(['squeue','-h','-j',value['job_id'],'-o','%i|%T|%M|%R'],capture_output=True,text=True,check=True)
 value['queue']=q.stdout.strip();print(json.dumps(value))
''')
    info.update(submitted=True,**submitted)
    record.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    guide=f'''# Foundation v3 — job {info['job_id']}

Code: `{source}`
Kết quả: `{suite}`
GPU: MIG 2g.35gb, QoS mig2-35. Slurm tự chạy khi đóng SSH/tắt máy.
Kế hoạch 45 runs (SigLIP 2 + StreetCLIP + DINOv2 × 5 classifier × 3 seed), đủ 124 output labels.
Encoder frozen; chỉ train classifier. Không bật prototype/XAI ở lượt này.
DINOv2-B/14 công khai được dùng theo yêu cầu người dùng trong lúc đợi quyền
DINOv3. Không báo kết quả DINOv2 thành DINOv3. Cả ba model hiện tại không cần token.
Walltime 12 giờ mỗi allocation; nếu hết thời gian thì resume cùng lệnh dưới.

## Xem khi bạn cần

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
squeue -j {info['job_id']} -o '%.12i %.12T %.12M %R'
tail -n 40 {info['log_out']}
cat {suite}/status.json
sacct -j {info['job_id']} --format=JobID,State,ExitCode,Elapsed
```

## Resume (chỉ sau khi job cũ đã dừng)

```bash
sbatch --qos=mig2-35 --export='{env}' {batch}
```

Tự resume feature batch và classifier epoch. Không đổi snapshot/config.
Để thêm DINOv3 sau khi được duyệt: tải bằng `python hpc/prefetch_dinov3.py`
trên Windows, rồi dùng config/output mới. Không đổi plan của run DINOv2 này.

## Sau khi hoàn tất

Trong thư mục kết quả: `test_mean_std.csv`, `test_summary.csv`,
`validation_summary.csv`, `selected_by_validation.json`, và `complete.json`
hoặc `partial_complete.json`. Mỗi encoder/head/seed giữ best.pt, last.pt và
báo cáo riêng. Nhãn không có ground truth test được ghi null.
Giữ pretrained assets ở `{REMOTE_ROOT}/models/foundation_v3` khi dùng head.
Kết quả Fusion cũ được giữ nguyên. Không có monitor tự động.
'''
    (ROOT/'output').mkdir(exist_ok=True)
    (ROOT/'output/foundation_v3_run.md').write_text(guide,encoding='utf-8')
    print(json.dumps({'stage':'submitted',**info}),flush=True)


if __name__=='__main__':main()
