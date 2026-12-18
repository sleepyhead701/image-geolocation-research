"""Download completed report and the small portable checkpoints, with SHA checks."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import zipfile
from deploy_gated_v2 import ROOT,REMOTE_ROOT,SSH,remote_python


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/geobench_final_20261121')
    a=p.parse_args()
    receipt=json.loads((ROOT/'artifacts/geobench_report_deployment.json').read_text())
    own=json.loads((ROOT/'artifacts/geobench_deployment.json').read_text())
    result=remote_python(f'''
from pathlib import Path
import hashlib,json,zipfile
root=Path({REMOTE_ROOT!r}).resolve();directory=Path({receipt['output']!r}).resolve()
assert directory.is_relative_to(root)
marker=directory/'complete.json'
if not marker.exists():
 print(json.dumps({{'ready':False,'message':'The final report is not complete yet; no partial report downloaded'}}))
else:
 completed=json.loads(marker.read_text());assert completed['status']=='COMPLETE' and completed['models']==17
 assert completed['audited_results']==23
 audit=directory/'prediction_audit.json'
 with audit.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==completed['prediction_audit_sha256']
 report=directory/'Bao_cao_GeoGuessr_benchmark.html'
 with report.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==completed['report_sha256']
 archive=directory/'deliverables.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for path in directory.iterdir():
   if path.is_file() and path.suffix in ('.html','.json','.csv','.png','.svg'):
    z.write(path,path.name)
  for seed in (406,407,408):
   path=Path({own['output']!r})/f'ours/seed_{{seed}}/inference.pt'
   assert path.resolve().is_relative_to(root)
   z.write(path,f'checkpoints/seed_{{seed}}.pt')
 with archive.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
 print(json.dumps({{'ready':True,'path':str(archive),'sha256':checksum,'bytes':archive.stat().st_size}}))
''',timeout=180)
    if not result['ready']:
        print(json.dumps(result,ensure_ascii=False));raise SystemExit(3)
    a.output.mkdir(parents=True,exist_ok=True);destination=a.output/'deliverables.zip'
    with destination.open('wb') as f:
        subprocess.run([*SSH,'cat '+shlex.quote(result['path'])],stdout=f,check=True,timeout=600)
    with destination.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=result['sha256']:raise ValueError('Downloaded archive checksum mismatch')
    with zipfile.ZipFile(destination) as z:
        for info in z.infolist():
            if not (a.output/info.filename).resolve().is_relative_to(a.output.resolve()):raise ValueError('Unsafe archive path')
        z.extractall(a.output)
    print(json.dumps({'ready':True,'directory':str(a.output),'sha256':actual},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
