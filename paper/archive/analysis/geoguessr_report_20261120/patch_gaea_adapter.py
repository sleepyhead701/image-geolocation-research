import base64,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/geobench_gaea_deployment.json').read_text())
files={n:base64.b64encode((root/n).read_bytes()).decode() for n in (
    'geofusion/geobench_vlm.py','geofusion/geobench_peft.py','tests/test_geobench_peft.py')}
result=h.remote_python(f'''
import json,hashlib,base64,subprocess
from pathlib import Path
root=Path({h.REMOTE_ROOT!r});source=Path({receipt['source']!r});assert source.resolve().is_relative_to(root)
state=subprocess.check_output(['squeue','-h','-j',{receipt['jobs'][0]['evaluate_job']!r},'-o','%T'],text=True).strip()
assert state=='PENDING',state
path=source/'geofusion/geobench_vlm.py';old=hashlib.sha256(path.read_bytes()).hexdigest()
history=source/'source_history';history.mkdir(exist_ok=True);(history/('geobench_vlm_'+old+'.py')).write_bytes(path.read_bytes())
snapshot=json.loads((source/'snapshot_sha256.json').read_text())
for name,encoded in {files!r}.items():
 path=source/name;path.write_bytes(base64.b64decode(encoded));compile(path.read_text(),str(path),'exec')
 snapshot[name]=hashlib.sha256(path.read_bytes()).hexdigest()
(source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2))
subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q','tests/test_geobench_peft.py'],cwd=source,check=True)
print(json.dumps({{'source':str(source),'old_sha256':old,'new_sha256':snapshot['geofusion/geobench_vlm.py'],
 'reason':'Map all 392 released GAEA adapter tensors bijectively across Qwen2.5-VL module refactor; no weights discarded'}}))
''',timeout=120)
(root/'artifacts/geobench_gaea_adapter_fix.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
