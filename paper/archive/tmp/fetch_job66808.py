import base64
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hpc'))
import deploy_gated_v2 as hpc
hpc.SSH=[s.replace('ConnectTimeout=8','ConnectTimeout=25') for s in hpc.SSH]

value=hpc.remote_python(r'''
from pathlib import Path
import json,base64,hashlib
root=Path('/datastore/binhvp/DinhThienPhuc')
run=root/'runs/external_osv5m_eval_repaired_20261119_214913'
old=root/'runs/streetclip_lora_rerank_20261113_185850'
paths={n:run/n for n in ['complete.json','experiment.json','test_mean_std.csv','global_vs_rerank_paired.csv','external_final_coverage.json']}
for seed in (406,407,408):
 for variant in ('external_global','external_rerank'):
  for name in ('metrics.json','per_class.csv'):
   key=f'seed_{seed}/{variant}/{name}';paths[key]=run/f'seed_{seed}/{variant}/{name}'
 for name in ('metrics.json','per_class.csv'):
  paths[f'old/seed_{seed}/{name}']=old/f'seed_{seed}/lora_classwise_rerank/test/{name}'
files={}
for key,path in paths.items():
 data=path.read_bytes();files[key]={'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}
print(json.dumps(files))
''',timeout=180)
folder=Path(__file__).resolve().parents[1]/'analysis/job66808_results'
folder.mkdir(parents=True,exist_ok=True)
for name,entry in value.items():
 data=base64.b64decode(entry['base64'])
 assert hashlib.sha256(data).hexdigest()==entry['sha256']
 path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():assert path.read_bytes()==data,'Downloaded result changed'
 else:path.write_bytes(data)
proof={name:entry['sha256'] for name,entry in value.items()}
(folder/'download_sha256.json').write_text(json.dumps(proof,indent=2)+'\n')
complete=json.loads((folder/'complete.json').read_text())
coverage=json.loads((folder/'external_final_coverage.json').read_text())
print(json.dumps({'files':len(value),'coverage':{k:v for k,v in coverage.items() if k!='country_counts'},
 'trained_any_parameters':complete['trained_any_parameters'],
 'original_inputs_unchanged':complete['original_inputs_unchanged'],
 'results':complete['results'],
 'seed406':json.loads((folder/'seed_406/external_rerank/metrics.json').read_text())},indent=2))
