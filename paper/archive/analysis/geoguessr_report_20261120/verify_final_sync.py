"""Read-only verification of queued report sources and the GLOBE token budget."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'hpc'))
import deploy_gated_v2 as h

report = json.loads((root / 'artifacts/geobench_report_deployment.json').read_text())
vlm = json.loads((root / 'artifacts/geobench_vlm_deployment.json').read_text())
qwen_job=next(j['evaluate_job'] for j in vlm['jobs'] if j['model']=='qwen2')
expected = hashlib.sha256((root / 'geofusion/geobench_report.py').read_bytes()).hexdigest()
result = h.remote_python(f'''
import hashlib,json,subprocess
from pathlib import Path
report=Path({report['source']!r})
code=report/'geofusion/geobench_report.py'
actual=hashlib.sha256(code.read_bytes()).hexdigest()
assert actual=={expected!r}, 'Queued report differs from reviewed local source'
vlm=Path({vlm['source']!r})
spec=json.loads((vlm/'benchmark_specs/globe.json').read_text())
assert spec['max_new_tokens']==128
status=subprocess.check_output(['sacct','-X','-nP','-j',','.join(['91668','91670','91672',{qwen_job!r},'91744','91746','92171']),
    '--format=JobID,JobName,State,ExitCode,Elapsed'],text=True)
print(json.dumps({{'report_sha256':actual,'globe_max_new_tokens':spec['max_new_tokens'],
    'source_verified':True,'status':status}}))
''', timeout=120)
(Path(__file__).parent / 'final_source_verification.json').write_text(json.dumps(result, indent=2), encoding='utf8')
print(json.dumps(result, indent=2))
