import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
policy=Path(__file__).parent/'queue_policy_current.json'
campaign_path=(Path(json.loads(policy.read_text())['active_campaign']) if policy.exists()
               else Path(__file__).parent/'campaign.json')
campaign=json.loads(campaign_path.read_text(encoding='utf8'))
result=h.remote_python(f'''
import json,subprocess,hashlib
from datetime import datetime,timezone
from pathlib import Path
campaign={campaign!r};rows=[]
for entry in campaign['entries']:
 directory=Path(entry['output'])
 if entry['key']=='ours':
  for seed in (406,407,408):
   path=directory/f'seed_{{seed}}/complete.json'
   if path.exists():
    m=json.loads(path.read_text())['metrics']
    rows.append({{'model':'ours','seed':seed,'top1':m['top1_accuracy'],'top5':m['top5_accuracy'],'macro_f1':m['macro_f1_supported'],
        'f1_1_19':m['cohorts_by_unique_image_count']['1-19']['macro_f1_supported'],
        'f1_20_99':m['cohorts_by_unique_image_count']['20-99']['macro_f1_supported']}})
 else:
  path=directory/'complete.json'
  if path.exists():rows.append({{'model':entry['key'],'complete':True}})
states=subprocess.check_output(['sacct','-X','-nP','-j',','.join(campaign['evaluation_jobs']),'--format=JobID,JobName,State,ExitCode,Elapsed'],text=True)
done=len(rows)==len(campaign['evaluation_jobs'])
print(json.dumps({{'as_of_utc':datetime.now(timezone.utc).isoformat(),'partial':not done,'completed_results':rows,
 'slurm':states,'all_results_complete':done,'expected_configurations':len(campaign['entries']),
 'expected_evaluation_jobs':len(campaign['evaluation_jobs']),'campaign_path':{str(campaign_path)!r}}}))
''',timeout=120)
Path(__file__).with_name('current_run_snapshot.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
