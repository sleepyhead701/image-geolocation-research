"""Fix the queued report's per-seed completion lookup without touching training."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h

receipt=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
files={name:h.upload(root/name,h.REMOTE_ROOT+'/tmp/seed_marker_'+Path(name).name+'_'+h.digest(root/name)[:12])
       for name in ('geofusion/geobench_report.py','tests/test_geobench_report.py')}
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
 path=source/name;old=hashlib.sha256(path.read_bytes()).hexdigest()
 assert old==snapshot[name]
 backup=source/'source_history'/(path.stem+'_'+old+path.suffix)
 backup.parent.mkdir(exist_ok=True)
 if not backup.exists():backup.write_bytes(path.read_bytes())
 path.write_bytes(Path(asset['path']).read_bytes());compile(path.read_text(),str(path),'exec')
 snapshot[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 snapshot[backup.relative_to(source).as_posix()]=old
 changes.append({{'file':name,'old_sha256':old,'new_sha256':snapshot[name]}})
snapshot_path.write_text(json.dumps(snapshot,indent=2))
tested=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q','tests/test_geobench_report.py'],
    cwd=source,capture_output=True,text=True,check=True)
probe='import json;from pathlib import Path;from geofusion.geobench_report import collect;collect(json.loads(Path("campaign.json").read_text()))'
checked=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',probe],cwd=source,capture_output=True,text=True)
assert checked.returncode!=0 and 'FileNotFoundError' in checked.stderr
assert '/ours/complete.json' not in checked.stderr
value={{'as_of_utc':datetime.now(timezone.utc).isoformat(),'job_id':{receipt['job_id']!r},'changes':changes,
 'tests':tested.stdout.strip(),'incomplete_campaign_refused':True,
 'policy':'Report-only fix; independent seed markers accepted; no training, predictions or metrics changed'}}
(source/'seed_marker_fix.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''',timeout=120)
(root/'artifacts/geobench_report_seed_marker_fix.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
