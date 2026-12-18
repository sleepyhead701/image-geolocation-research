"""Read status and completed results for the OSV-only original StreetCLIP run."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/osv_pretrained_deployment.json').read_text(encoding='utf8'))
result=h.remote_python(f'''
import csv,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
receipt={receipt!r};directory=Path(receipt['output']);seeds=[]
states=subprocess.check_output(['sacct','-X','-nP','-j',receipt['preparation_job']+','+receipt['job_id'],
 '--format=JobID,JobName,State,ExitCode,Elapsed,NodeList'],text=True)
for seed in (406,407,408):
 d=directory/f'seed_{{seed}}';marker=d/'complete.json';r={{'seed':seed,'complete':marker.exists()}}
 if marker.exists():
  proof=json.loads(marker.read_text());assert proof['initialization']=='original-streetclip-pretrained-osv-only'
  assert not proof['geoguessr_checkpoints_loaded']
  r['split_counts']=proof['split_counts'];r['initialization']=proof['initialization']
  r['metrics']={{variant:json.loads((d/f'test/{{variant}}/metrics.json').read_text())
    for variant in ('global','rerank')}}
 seeds.append(r)
marker=directory/'complete.json';done=json.loads(marker.read_text()) if marker.exists() else None
if done:
 assert not done['geoguessr_checkpoints_loaded'] and done['split_counts']=={{'train':100000,'val':10000,'test':10000}}
csv_path=directory/'test_mean_std.csv'
with csv_path.open(newline='') if csv_path.exists() else open('/dev/null') as f:table=list(csv.DictReader(f))
result={{'as_of_utc':datetime.now(timezone.utc).isoformat(),'job_id':receipt['job_id'],
 'slurm':states,'output':str(directory),'all_seeds_complete':all(s['complete'] for s in seeds),
 'complete':done,'summary_csv':table,'seeds':seeds}}
if not done:
 for kind in ('log','error_log'):
  path=Path(receipt[kind])
  if path.exists():
   with path.open('rb') as f:
    f.seek(max(0,path.stat().st_size-7000));result[kind+'_tail']=f.read().decode('utf8',errors='replace')
print(json.dumps(result))
''',timeout=120)
destination=root/'analysis/osv_native_status_20261122.json'
destination.write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='seeds'},indent=2))
