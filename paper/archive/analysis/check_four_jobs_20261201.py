"""Read-only status and prediction audit for the four explicitly requested jobs."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path('F:/geoguessr')
sys.path.insert(0, str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python


ce = json.loads((ROOT/'artifacts/streetclip_linear_ce_rerank_20261130_202845.deployment.json').read_text())
crop = json.loads((ROOT/'artifacts/streetclip_crop_trials_20261130_215818.deployment.json').read_text())
jobs = [{'method': 'linear_ce', **{key: ce[key] for key in ('job_id','source','output','log','error_log')}},
        *[{'source': crop['source'], **job} for job in crop['jobs']]]

REMOTE = r'''
import csv,hashlib,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
from statistics import mean,stdev
jobs=JOB_DATA
root=Path('/datastore/binhvp/DinhThienPhuc')
manifest_sha='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
prepared=root/'projects/geobench_20261121_143145/artifacts/streetclip_visual_split_20261110'
def read_json(path):return json.loads(path.read_text())
def read_csv(path):
 with path.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))
def sha(path):
 with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
assert sha(prepared/'manifest.csv')==manifest_sha
labels=read_json(prepared/'labels.json');label_ids={label:i for i,label in enumerate(labels)}
support=read_csv(prepared/'class_support.csv')
test={row['relative_path']:row for row in read_csv(prepared/'manifest.csv') if row['split']=='test'}
assert len(test)==7504 and len(labels)==124
fields=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
def audit(directory):
 predictions=read_csv(directory/'predictions.csv')
 rows={row['relative_path']:row for row in predictions}
 assert len(rows)==len(predictions)==len(test) and set(rows)==set(test),str(directory)
 tp=[0]*124;gt=[0]*124;pred=[0]*124;correct5=0;top5sets={}
 for path,row in rows.items():
  assert row['true_label']==test[path]['label'],path
  ranked=json.loads(row['top5_labels'])
  assert len(ranked)==len(set(ranked))==5 and all(label in label_ids for label in ranked)
  assert ranked[0]==row['predicted_label']
  target=label_ids[test[path]['label']];guess=label_ids[ranked[0]]
  gt[target]+=1;pred[guess]+=1;tp[target]+=int(target==guess)
  correct5+=int(test[path]['label'] in ranked)
  top5sets[path]=frozenset(ranked)
 f1=[2*tp[i]/(gt[i]+pred[i]) if gt[i]+pred[i] else 0. for i in range(124)]
 active=[i for i in range(124) if gt[i]]
 result={'top1_accuracy':sum(tp)/7504,'top5_accuracy':correct5/7504,
         'macro_f1_supported':mean(f1[i] for i in active)}
 assert len(active)==111
 for group,low,high,samples in [('1-19',1,19,36),('20-99',20,99,269)]:
  members=[i for i in active if low<=int(support[i]['unique_images'])<=high]
  assert sum(gt[i] for i in members)==samples
  result['macro_f1_'+group]=mean(f1[i] for i in members)
 for group,low,high in [('1-19',1,19),('20-99',20,99)]:
  result['macro_f1_'+group]=mean(f1[i] for i in active if low<=int(support[i]['unique_images'])<=high)
 metric=read_json(directory/'metrics.json')
 assert metric['samples']==7504 and metric['manifest_sha256']==manifest_sha
 expected={key:metric[key] for key in fields[:3]}
 for group in ('1-19','20-99'):
  expected['macro_f1_'+group]=metric['cohorts_by_unique_image_count'][group]['macro_f1_supported']
 assert all(abs(result[key]-expected[key])<1e-12 for key in fields),str(directory)
 return {'samples':7504,'supported_labels':len(active),'metrics':result,
   'predictions_sha256':sha(directory/'predictions.csv'),'metrics_sha256':sha(directory/'metrics.json')},top5sets
result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':manifest_sha,'jobs':[]}
identifiers=','.join(job['job_id'] for job in jobs)
for name,command in [
 ('queue',['squeue','-h','-j',identifiers,'-o','%i|%j|%T|%M|%R']),
 ('accounting',['sacct','-nP','-X','-j',identifiers,'--format=JobID,JobName,State,Elapsed,ExitCode,Start,End,NodeList'])]:
 process=subprocess.run(command,capture_output=True,text=True)
 result[name]={'returncode':process.returncode,'stdout':process.stdout.strip(),'stderr':process.stderr.strip()}
baseline=root/'runs/geobench_20261121_143145/ours'
baseline_rows=[];baseline_sets={}
for seed in (406,407,408):
 audited,sets=audit(baseline/f'seed_{seed}/test')
 baseline_rows.append({'seed':seed,**audited});baseline_sets[seed]=sets
result['baseline']={'per_seed':baseline_rows,'statistics':{key:{'mean':mean(row['metrics'][key] for row in baseline_rows),
 'std':stdev(row['metrics'][key] for row in baseline_rows)} for key in fields}}
for job in jobs:
 output=Path(job['output'])
 item={**job,'output_exists':output.exists(),'complete':(output/'complete.json').exists()}
 for filename in ('selected_by_validation.json','complete.json','test_mean_std.csv'):
  path=output/filename
  if path.exists():
   if filename.endswith('.csv'):item['summary_csv']=read_csv(path)
   elif filename=='complete.json':
    complete=read_json(path)
    item['completion_checks']={key:complete.get(key) for key in ('original_inputs_unchanged','global_replay_passed',
      'baseline_replay_passed','top5_preserved','local_head_training_runs','training_runs','variant_chosen_by_validation')}
    item['complete_sha256']=sha(path)
   else:item['validation_selection']=read_json(path)
 if output.exists():
  item['training_progress']=[]
  for path in sorted(output.rglob('validation_history.csv')):
   rows=read_csv(path)
   item['training_progress'].append({'path':str(path.relative_to(output)),'last':rows[-1] if rows else None})
  item['cache_progress']={str(path.relative_to(output)):read_json(path) for path in output.glob('clahe_features/seed_*/progress.json')}
  measured={}
  pools={}
  for path in sorted(output.glob('seed_*/*/test/predictions.csv')):
   seed=int(path.parents[2].name.removeprefix('seed_'));variant=path.parents[1].name
   checked,sets=audit(path.parent)
   measured.setdefault(variant,[]).append({'seed':seed,**checked});pools[(seed,variant)]=sets
   if job['method']!='linear_ce':assert sets==baseline_sets[seed],'Crop method changed Top-5'
  if job['method']=='linear_ce':
   for seed in (406,407,408):
    if (seed,'linear_ce_classwise_rerank') in pools:
     assert pools[(seed,'linear_ce_classwise_rerank')]==pools[(seed,'linear_ce_global')]
  item['audited_results']={variant:{'per_seed':rows,'runs':len(rows),'statistics':{
    key:{'mean':mean(row['metrics'][key] for row in rows),'std':stdev(row['metrics'][key] for row in rows) if len(rows)>1 else None,
         'delta_vs_release_pp':100*(mean(row['metrics'][key] for row in rows)-result['baseline']['statistics'][key]['mean'])}
    for key in fields}} for variant,rows in measured.items()}
  for summary in item.get('summary_csv',[]):
   variant=summary['variant']
   measured_summary=item['audited_results'].get(variant)
   if measured_summary and measured_summary['runs']==3:
    for field in fields:
     for statistic in ('mean','std'):
      assert abs(float(summary[field+'_'+statistic])-measured_summary['statistics'][field][statistic])<1e-12
  if item['complete']:
   assert item['audited_results'] and all(value['runs']==3 for value in item['audited_results'].values())
 for name in ('log','error_log'):
  path=Path(job[name])
  if path.exists():
   with path.open('rb') as handle:
    handle.seek(max(0,path.stat().st_size-10000));tail=handle.read().decode('utf-8',errors='replace')
   item[name+'_tail']=tail[-8000:]
 result['jobs'].append(item)
print(json.dumps(result))
'''.replace('JOB_DATA',repr(jobs))


def main():
    report = remote_python(REMOTE,timeout=180)
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder = ROOT/'outputs'/f'four_jobs_audit_{stamp}'
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'verified_status_and_results.json'
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    compact = {'path':str(path),'checked_at_utc':report['checked_at_utc'],
        'queue':report['queue'],'accounting':report['accounting'],'baseline':report['baseline']['statistics'],
        'jobs':[{key:job.get(key) for key in ('method','job_id','complete','training_progress','cache_progress',
          'validation_selection','completion_checks','audited_results','error_log_tail')} for job in report['jobs']]}
    print(json.dumps(compact,ensure_ascii=False))


if __name__=='__main__':
    main()
