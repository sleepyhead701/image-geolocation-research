"""Finalize queued report/GPS snapshots and retain configuration revision evidence."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
gps=json.loads((root/'artifacts/geobench_gps_deployment.json').read_text())
targets=[(report['source'],'geofusion/geobench_report.py'),
         (report['source'],'tests/test_geobench_report.py'),
         (report['source'],'analysis/geoguessr_report_20261120/literature_catalog_current.json'),
         (gps['source'],'geofusion/geobench_gps.py')]
assets=[]
for source,name in targets:
    asset=h.upload(root/name,h.REMOTE_ROOT+'/tmp/final_'+Path(name).name+'_'+h.digest(root/name)[:12])
    assets.append({'source':source,'name':name,'asset':asset})
proof=json.loads((root/'artifacts/geobench_globe_budget_update.json').read_text())
result=h.remote_python(f'''
from pathlib import Path
import hashlib,json,subprocess
root=Path({h.REMOTE_ROOT!r}).resolve()
state=subprocess.check_output(['squeue','-h','-j',{report['job_id']!r},'-o','%T'],text=True).strip();assert state=='PENDING'
for item in {assets!r}:
 source=Path(item['source']).resolve();assert source.is_relative_to(root)
 path=source/item['name'];path.write_bytes(Path(item['asset']['path']).read_bytes())
 if path.suffix=='.py':compile(path.read_text(),str(path),'exec')
 marker=source/'snapshot_sha256.json';snapshot=json.loads(marker.read_text())
 snapshot[item['name']]=hashlib.sha256(path.read_bytes()).hexdigest();marker.write_text(json.dumps(snapshot,indent=2))
source=root/'projects/geobench_vlm_20261121_143652'
(source/'decoding_budget_revision.json').write_text(json.dumps({proof!r},indent=2))
subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q','tests/test_geobench_report.py'],cwd=Path({report['source']!r}),check=True)
print(json.dumps({{'report_queued':True,'final_sources_synchronized':True}}))
''',timeout=120)
(root/'artifacts/geobench_final_sync.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
