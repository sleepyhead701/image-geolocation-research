"""Read-only preparation evidence for the explicitly requested dense pair."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python

code=r'''
import json,subprocess,shutil,hashlib
from pathlib import Path
from datetime import datetime,timezone
root=Path('/datastore/binhvp/DinhThienPhuc')
base=root/'runs/lt_soups_matched_ablations_20261207_164003_full_train'
source=root/'projects/geoguessr_lt_soups_recovery_20261208_144948'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
queue=[]
for j in subprocess.run(['squeue','-r','-u','binhvp','-h','-o','%i'],capture_output=True,text=True,check=True).stdout.split():
 text=subprocess.run(['scontrol','show','job','-o',j],capture_output=True,text=True,check=True).stdout
 if any(x in text for x in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):queue.append({'id':j,'description':text.strip()})
required=['geofusion/streetclip_xai_regions.py','geofusion/streetclip_xai_rerank.py','geofusion/lt_soups_math.py','geofusion/durable_json.py','artifacts/streetclip_visual_split_20261110/manifest.csv']
expected={}
for seed in [406,407,408]:
 d=base/f'seed_{seed}';training=read(d/'training_complete.json');cache=read(d/'features/complete.json')
 e={'inference.pt':training['inference_sha256']}
 assert sha(d/'inference.pt')==e['inference.pt']
 e.update({'features/'+n:v for n,v in cache['sha256'].items()})
 for n in ['features/complete.json','features/spec.json','training_complete.json','ltsoups_rerank/test/metrics.json','ltsoups_rerank/test/predictions.csv']:
  e[n]=sha(d/n)
 expected[str(seed)]=e
result={'time_utc':datetime.now(timezone.utc).isoformat(),'free_GiB':shutil.disk_usage(root).free/1024**3,
 'queue':queue,'source':str(source),'base_run':str(base),'source_files':{n:(source/n).is_file() for n in required},
 'completed':read(base/'ablation_complete.json')['single_model_identity_checks'],
 'baseline_macro_f1':next(x for x in read(base/'complete.json')['results'] if x['variant']=='ltsoups_rerank')['macro_f1_supported_mean'],
 'expected_inputs':expected}
print(json.dumps(result))
'''
r=remote_python(code,timeout=90)
(ROOT/'artifacts/fulltrain_dense_20261211_preflight.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in r.items() if k!='expected_inputs'},ensure_ascii=False,indent=2))
