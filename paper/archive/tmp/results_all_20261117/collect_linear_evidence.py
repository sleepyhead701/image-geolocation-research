from pathlib import Path
import hashlib,json,sys
root=Path('F:/geoguessr')
sys.path.insert(0,str(root/'hpc'))
from deploy_gated_v2 import remote_python
payload=remote_python('''
from pathlib import Path
import hashlib,json
p=Path('/datastore/binhvp/DinhThienPhuc/runs/streetclip_linear_la_20261113_231849')
names=['complete.json','experiment.json','test_mean_std.csv','selected_by_validation.json',
       'validation_summary.csv','tail_precision_recall.csv','frozen_ce_reproduction.csv',
       'comparison_vs_linear_ce.csv','prior_reference_results.csv']
result=[]
for name in names:
 data=(p/name).read_bytes()
 result.append({'name':name,'sha256':hashlib.sha256(data).hexdigest(),'text':data.decode('utf8')})
print(json.dumps(result))
''')
target=root/'output/analysis/streetclip_linear_la_20261113_231849'
target.mkdir(parents=True,exist_ok=True)
for record in payload:
 data=record['text'].encode('utf8')
 assert hashlib.sha256(data).hexdigest()==record['sha256']
 (target/record['name']).write_bytes(data)
print('Downloaded and verified',len(payload),'Linear LA evidence files')
