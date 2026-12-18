from pathlib import Path
import hashlib
import json
import sys

root=Path('F:/geoguessr')
sys.path.insert(0,str(root/'hpc'))
from deploy_gated_v2 import remote_python

payload=remote_python('''
from pathlib import Path
import hashlib,json,subprocess
root=Path('/datastore/binhvp/DinhThienPhuc')
output=root/'runs/streetclip_lora_rerank_20261113_185850'
names=['complete.json','experiment.json','test_mean_std.csv','comparison_five_metrics.csv',
       'deltas_percentage_points.csv','paired_changes.csv','selected_by_validation.csv']
for seed in (406,407,408):
 for rel in ['complete.json','gpu_preflight.json','validation_replay.json','test_replay.json',
             'classwise/training_complete.json','classwise/validation_history.csv',
             'lora_global/test/metrics.json','lora_global/test/per_class.csv',
             'lora_classwise_rerank/test/metrics.json','lora_classwise_rerank/test/per_class.csv']:
  names.append(f'seed_{seed}/'+rel)
files=[]
for name in names:
 path=output/name
 data=path.read_bytes()
 files.append({'path':name,'sha256':hashlib.sha256(data).hexdigest(),'text':data.decode('utf8')})
status=subprocess.run(['sacct','-j','23357','-n','-X','--format=JobID,JobName,State,Elapsed,ExitCode','-P'],capture_output=True,text=True,check=True)
print(json.dumps({'remote_output':str(output),'status':status.stdout.strip(),'files':files}))
''',timeout=90)
folder=root/'output/analysis/streetclip_lora_rerank_20261113_185850'
folder.mkdir(parents=True,exist_ok=True)
for item in payload['files']:
    path=folder/item['path']
    assert path.resolve().is_relative_to(folder.resolve())
    data=item['text'].encode('utf8')
    assert hashlib.sha256(data).hexdigest()==item['sha256']
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
verification={'remote_output':payload['remote_output'],'status':payload['status'],
              'downloaded_files':len(payload['files']),
              'sha256':{f['path']:f['sha256'] for f in payload['files']}}
(folder/'download_verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf8')
print(json.dumps({'folder':str(folder),'status':payload['status'],'files':len(payload['files'])}))
