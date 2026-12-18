"""Check exported adapters and heads against their original training files."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/geobench_deployment.json').read_text())
code=f'''
import json,torch,hashlib
from pathlib import Path
torch.set_num_threads(1)
root=Path({h.REMOTE_ROOT!r}).resolve();directory=Path({receipt['output']!r})/'ours'
checked=[];pending=[]
for seed in (406,407,408):
 d=directory/f'seed_{{seed}}';marker=d/'complete.json'
 if not marker.exists():pending.append(seed);continue
 complete=json.loads(marker.read_text());export=d/'inference.pt'
 with export.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==complete['inference_sha256']
 state=torch.load(export,map_location='cpu',weights_only=True)
 global_state=torch.load(d/'global/best.pt',map_location='cpu',weights_only=True)
 local_state=torch.load(d/'local/best.pt',map_location='cpu',weights_only=True)
 for exported,original in ((state['head'],global_state['head']),
                           (state['adapters'],global_state['adapters']),
                           (state['local_head'],local_state['model'])):
  assert set(exported)==set(original)
  assert all(torch.equal(exported[k],original[k]) for k in exported)
 assert state['seed']==seed and len(state['labels'])==124
 assert state['lambda']==complete['selection']['local']['weight']
 assert state['size']==[672,294] and state['crop_size']==336
 assert state['native_weights']==complete['plan']['native_weights']
 checked.append({{'seed':seed,'adapter_tensors':len(state['adapters']),
  'global_head_equal':True,'local_head_equal':True,'adapters_equal':True,'lambda_equal':True,
  'native_weights_equal':True,'inference_sha256':complete['inference_sha256']}})
print(json.dumps({{'checked':checked,'pending':pending,'policy':'Read-only serialization checks; no image/model forward pass on login node'}}))
'''
result=h.remote_python(f'''
import subprocess,json
from pathlib import Path
root=Path({h.REMOTE_ROOT!r})
r=subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-c',{code!r}],capture_output=True,text=True,check=True)
print(r.stdout.strip().splitlines()[-1])
''',timeout=120)
(Path(__file__).parent/'export_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
