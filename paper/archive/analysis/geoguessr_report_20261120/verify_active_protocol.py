"""Read-only confirmation that the GPU worker and queued report use the revision."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
native=json.loads((root/'artifacts/geobench_vlm_deployment.json').read_text())
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
model=next(j for j in native['jobs'] if j['model']=='qwen4')
qwen2=next(j for j in native['jobs'] if j['model']=='qwen2')
result=h.remote_python(f'''
import json,re,subprocess
from pathlib import Path
directory=Path({model['output']!r})
preflight=directory.with_name(directory.name+'_preflight')
config=json.loads((preflight/'processor_configuration.json').read_text())
assert config['max_pixels']==802816
assert config['resolved_configuration']['size']['longest_edge']==802816
plan=json.loads((preflight/'plan.json').read_text());assert plan['qwen_pixel_budget_enforced']
assert plan['samples']==2 and plan['preflight_only'] and plan['ui_mask']
info=subprocess.check_output(['scontrol','show','job',{report['job_id']!r},'-o'],text=True)
dependency=re.search(r'\\bDependency=(\\S+)',info).group(1)
assert {qwen2['evaluate_job']!r} in re.findall(r'\\d+',dependency)
assert '91726' not in re.findall(r'\\d+',dependency)
print(json.dumps({{'qwen4_corrected_gpu_preflight_started':True,'actual_config_max_pixels':802816,
 'validation_only_preflight_complete':(preflight/'complete.json').exists(),
 'full_test_started':(directory/'plan.json').exists(),'report_dependency_corrected':True,
 'replacement_qwen2_job':{qwen2['evaluate_job']!r}}}))
''',timeout=60)
(Path(__file__).parent/'active_protocol_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
