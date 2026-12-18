"""Read and audit the six completed runs; never request GPU or submit jobs."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
campaign=json.loads((root/'analysis/geoguessr_report_20261120/campaign_reduced_20261122.json').read_text(encoding='utf8'))
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
code=f'''
import csv,json,math
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
from geobaseline.io import file_sha256,load_json
from geofusion.geobench_report import NAMES,FIELDS,validate_metrics,aggregate_metrics,MANIFEST
from geofusion.geobench_audit import audit_predictions
campaign={campaign!r};records=[];summary=[];evidence=[]
for entry in campaign['entries']:
 directory=Path(entry['output']);metrics=[];sources=[]
 if entry['key']=='ours':
  for seed in (406,407,408):
   parent=directory/f'seed_{{seed}}';complete=load_json(parent/'complete.json')
   assert complete['plan']['seed']==seed and complete['metrics']['retrained']
   assert file_sha256(parent/'inference.pt')==complete['inference_sha256']
   m=load_json(parent/'test/metrics.json');assert m['seed']==seed
   metrics.append(m);sources.append(parent/'test')
 else:
  complete=load_json(directory/'complete.json');m=load_json(directory/'metrics.json')
  assert complete['plan']['samples']==7504 and not complete['plan']['preflight_only']
  assert complete['plan']['ui_mask'] and complete['plan']['model']['key']==entry['key']
  metrics=[m];sources=[directory]
 for source,m in zip(sources,metrics):
  validate_metrics(m)
  with (source/'per_class.csv').open(encoding='utf8',newline='') as f:pc=list(csv.DictReader(f))
  f1=[float(r['f1']) for r in pc if r['f1'] not in ('','None')]
  assert len(f1)==111 and abs(mean(f1)-m['macro_f1_supported'])<1e-10
  evidence.append({{'path':str(source/'metrics.json'),'sha256':file_sha256(source/'metrics.json')}})
 record={{**entry,'metrics':metrics}};records.append(record)
 item={{'key':entry['key'],'name':NAMES[entry['key']],'regime':entry['kind'],
  'runs':len(metrics),'stats':aggregate_metrics(metrics),
  'per_seed':[{{'seed':m.get('seed'),**validate_metrics(m)}} for m in metrics]}}
 if entry['key']!='ours':
  item['diagnostics']={{key:m.get(key) for key in ('invalid_schema_samples','invalid_country_names','duplicate_names','invalid_top1_samples')}}
  item['paper_filtered_metrics']=validate_metrics(dict(load_json(directory/'paper_normalization_sensitivity.json'),manifest_sha256=MANIFEST))
  item['processor_plan']={{key:complete['plan'].get(key) for key in ('max_pixels','max_new_tokens','dtype','qwen_pixel_budget_enforced')}}
 summary.append(item)
audit=audit_predictions(records,Path({report['source']!r})/'artifacts/streetclip_visual_split_20261110')
assert audit['audited_results']==6
own=next(r for r in summary if r['key']=='ours')
comparisons=[{{'model':r['name'],**{{field:100*(own['stats'][field]['mean']-r['stats'][field]['mean']) for field in FIELDS}}}}
 for r in summary if r['key']!='ours']
print(json.dumps({{'as_of_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':MANIFEST,
 'samples_per_run':7504,'output_labels':124,'supported_test_labels':111,
 'cohorts':{{'1-19':{{'images':36,'supported_labels':24}},'20-99':{{'images':269,'supported_labels':31}}}},
 'results':summary,'ours_minus_baseline_percentage_points':comparisons,'prediction_audit':audit,'evidence':evidence,
 'scope':'Four retained configurations only; 13 postponed baselines were not evaluated'}}))
'''
result=h.remote_python(f'''
import subprocess,json
from pathlib import Path
root=Path({h.REMOTE_ROOT!r})
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{code!r}],
 cwd=Path({report['source']!r}),capture_output=True,text=True,check=True)
print(r.stdout.strip().splitlines()[-1])
''',timeout=120)
output=root/'outputs/geoguessr_benchmark_reduced_20261123';output.mkdir(exist_ok=True)
(output/'Ket_qua_da_kiem_chung.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False,indent=2))
