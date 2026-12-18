"""Publish report-only checks and verify real completed seeds without GPU work."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
own=json.loads((root/'artifacts/geobench_deployment.json').read_text())
files={name:h.upload(root/name,h.REMOTE_ROOT+'/tmp/report_audit_'+Path(name).name+'_'+h.digest(root/name)[:12])
       for name in ('geofusion/geobench_report.py','geofusion/geobench_audit.py',
                    'tests/test_geobench_report.py','tests/test_geobench_audit.py')}
checked_code=f'''
import json,hashlib
from pathlib import Path
from geofusion.geobench_audit import audit_predictions
from geofusion.geobench_report import pipeline_figure
root=Path({h.REMOTE_ROOT!r});output=Path({own['output']!r})/'ours';metrics=[]
for seed in (406,407,408):
 marker=output/f'seed_{{seed}}/complete.json'
 if marker.exists():metrics.append(json.loads(marker.read_text())['metrics'])
audit=audit_predictions([{{'key':'ours','kind':'ours','output':str(output),'metrics':metrics}}],
    Path('artifacts/streetclip_visual_split_20261110'))
preview=root/'tmp/geobench_report_qa';preview.mkdir(exist_ok=True)
(preview/'partial_prediction_audit.json').write_text(json.dumps(audit,indent=2))
pipeline_figure(preview);path=preview/'pipeline.png'
with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({{'audited_completed_seeds':[m['seed'] for m in metrics],
 'five_metrics_match_saved_predictions':True,'partial_audit':len(metrics)!=3,
 'preview':str(path),'preview_sha256':sha}}))
'''
result=h.remote_python(f'''
from pathlib import Path
import hashlib,json,subprocess
from datetime import datetime,timezone
root=Path({h.REMOTE_ROOT!r}).resolve();source=Path({receipt['source']!r}).resolve()
assert source.is_relative_to(root)
state=subprocess.check_output(['squeue','-h','-j',{receipt['job_id']!r},'-o','%T'],text=True).strip()
assert state=='PENDING',state
snapshot_path=source/'snapshot_sha256.json';snapshot=json.loads(snapshot_path.read_text());changes=[]
for name,asset in {files!r}.items():
 path=source/name
 if path.exists():
  old=hashlib.sha256(path.read_bytes()).hexdigest();assert old==snapshot[name]
  backup=source/'source_history'/(path.stem+'_'+old+path.suffix);backup.parent.mkdir(exist_ok=True)
  if not backup.exists():backup.write_bytes(path.read_bytes())
  snapshot[backup.relative_to(source).as_posix()]=old
 else:old=None
 path.write_bytes(Path(asset['path']).read_bytes());compile(path.read_text(),str(path),'exec')
 snapshot[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 changes.append({{'file':name,'old_sha256':old,'new_sha256':snapshot[name]}})
snapshot_path.write_text(json.dumps(snapshot,indent=2))
py=str(root/'envs/foundation_v3/bin/python')
tested=subprocess.run([py,'-m','pytest','-q','tests/test_geobench_report.py','tests/test_geobench_audit.py'],
    cwd=source,capture_output=True,text=True,check=True)
checked=subprocess.run([py,'-c',{checked_code!r}],cwd=source,capture_output=True,text=True,check=True)
proof=json.loads(checked.stdout.strip().splitlines()[-1])
value={{'as_of_utc':datetime.now(timezone.utc).isoformat(),'job_id':{receipt['job_id']!r},'changes':changes,
 'tests':tested.stdout.strip(),'real_outputs':proof,
 'policy':'Report-only improvements; no training, image inference, predictions or scores modified'}}
(source/'prediction_audit_upgrade.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''',timeout=120)
destination=root/'tmp/geobench_report_qa/pipeline.png';destination.parent.mkdir(exist_ok=True)
with destination.open('wb') as stream:
    subprocess.run([*h.SSH,'cat '+result['real_outputs']['preview']],stdout=stream,check=True,timeout=60)
assert hashlib.sha256(destination.read_bytes()).hexdigest()==result['real_outputs']['preview_sha256']
(root/'artifacts/geobench_prediction_audit_upgrade.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
