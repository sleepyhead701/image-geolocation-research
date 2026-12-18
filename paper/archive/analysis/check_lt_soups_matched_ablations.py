"""Read-only progress and five-metric prediction audit for both matched controls.

Completion requires ablation_complete.json, which follows identity and old-input
preservation checks. A generic complete.json alone is insufficient.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from check_clahe_ltsoups_results import query
from check_four_jobs_20261201 import REMOTE as COMMON_AUDIT

NAME = 'lt_soups_matched_ablations_20261207_164003'


def remote_code(receipt):
    # Reuse the existing independent CSV/confusion-matrix audit, not trainer metrics.
    prefix, _ = COMMON_AUDIT.split("result={'checked_at_utc'", 1)
    jobs = [{'method': j['kind'], **j} for j in receipt['jobs']]
    code = prefix + '\njobs=' + repr(jobs) + '\n' + r'''
reference=root/'runs/lt_soups_tau05_reranker_20261203_155325'
result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'jobs':[],
        'completion_marker':'ablation_complete.json','read_only':True}
identifiers=','.join(j['job_id'] for j in jobs)
for name,command in [
 ('queue',['squeue','-h','-j',identifiers,'-o','%i|%j|%T|%M|%R']),
 ('accounting',['sacct','-nP','-X','-j',identifiers,
  '--format=JobID,JobName,State,Elapsed,ExitCode,Start,End,NodeList'])]:
 p=subprocess.run(command,capture_output=True,text=True)
 result[name]={'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip()}

def summarize(values):
 return {'per_seed':values,'runs':len(values),'statistics':{
  key:{'mean':mean(r['metrics'][key] for r in values),
       'std':stdev(r['metrics'][key] for r in values) if len(values)>1 else None}
  for key in fields}}

baseline=root/'runs/geobench_20261121_143145/ours'
for name,path in [('baseline',baseline),('kmeans_reference',reference)]:
 values=[]
 for seed in (406,407,408):
  d=path/f'seed_{seed}'
  if name=='kmeans_reference':d=d/'classifier_tau05_retrained_rerank'
  measured,_=audit(d/'test');values.append({'seed':seed,**measured})
 result[name]=summarize(values)

for job in jobs:
 output=Path(job['output']);source=Path(job['source'])
 assert output.resolve().is_relative_to(root) and source.resolve().is_relative_to(root)
 item={**job,'complete':False,'training_progress':[],'audited_results':{}}
 plan=read_json(output/'experiment.json');config=plan['config']
 assert plan['kind']==job['kind'] and config['seeds']==[406,407,408]
 assert config['classifier']['tau']==.5 and config['reranker']['tau']==.5
 assert plan['manifest_sha256']==manifest_sha
 item['seeds']=[]
 for seed in (406,407,408):
  d=output/f'seed_{seed}';members=[]
  for cap in config['caps']:
   for branch in range(config['members_per_cap']):
    member=d/f'members/cap_{cap}_member_{branch}'
    entry={'cap':cap,'branch':branch}
    for stage in ('warmup','finetune'):
     stage_dir=member/stage
     entry[stage+'_complete']=(stage_dir/'training_complete.json').exists()
     history=stage_dir/'history.csv'
     if history.exists():
      rows=read_csv(history);entry[stage+'_last_epoch']=rows[-1] if rows else None
    members.append(entry)
  info={'seed':seed,'members':members,'training_complete':(d/'training_complete.json').exists(),
        'cache_complete':(d/'features/complete.json').exists()}
  for stage in ('classifier','local'):
   stage_dir=d/stage
   for filename in ('history.csv','validation_history.csv'):
    history=stage_dir/filename
    if history.exists():
     rows=read_csv(history);info[stage+'_last_epoch']=rows[-1] if rows else None
   info[stage+'_complete']=(stage_dir/'training_complete.json').exists()
  progress=d/'features/progress.json'
  if progress.exists():info['cache_progress']=read_json(progress)
  item['seeds'].append(info)
  seal=d/'selection_sealed_before_test.json'
  if seal.exists():
   selected=read_json(seal);assert not selected['test_used_for_selection']
   info['validation_selection']=selected
 measured={};pools={}
 for path in sorted(output.glob('seed_*/*/test/predictions.csv')):
  seed=int(path.parents[2].name.removeprefix('seed_'));variant=path.parents[1].name
  value,sets=audit(path.parent)
  measured.setdefault(variant,[]).append({'seed':seed,**value});pools[seed,variant]=sets
 for seed in (406,407,408):
  if (seed,'ltsoups_rerank') in pools:
   assert pools[seed,'ltsoups_rerank']==pools[seed,'ltsoups_global'],'Reranker changed candidate pool'
 for variant,values in measured.items():
  summary=summarize(values)
  for key in fields:
   for name in ('baseline','kmeans_reference'):
    summary['statistics'][key]['delta_vs_'+name+'_pp']=100*(
      summary['statistics'][key]['mean']-result[name]['statistics'][key]['mean'])
  item['audited_results'][variant]=summary
 marker=output/'ablation_complete.json'
 if marker.exists():
  done=read_json(marker)
  assert done['kind']==job['kind'] and done['all_three_seeds_complete']
  assert done['old_reference_inputs_unchanged'] and done['original_baseline_unchanged']
  assert done['rerank_top5_preserved'] and not done['test_used_for_selection']
  if job['kind']=='full_train':
   assert set(done['single_model_identity_checks'])=={'406','407','408'}
   assert all(v['identity_verified'] for v in done['single_model_identity_checks'].values())
  assert all(v['runs']==3 for v in item['audited_results'].values())
  for row in read_csv(output/'test_mean_std.csv'):
   if row['variant']=='baseline_release_6433':expected=result['baseline']
   else:expected=item['audited_results'][row['variant']]
   for key in fields:
    for statistic in ('mean','std'):
     assert abs(float(row[key+'_'+statistic])-expected['statistics'][key][statistic])<1e-12
  item['complete']=True
  item['completion_sha256']=sha(marker)
  item['old_inputs_unchanged']=True
  item['single_model_identity_checks']=done['single_model_identity_checks']
 for name in ('log','error_log'):
  path=Path(job[name])
  if path.exists():
   with path.open('rb') as f:
    f.seek(max(0,path.stat().st_size-5000));item[name+'_tail']=f.read().decode('utf-8',errors='replace')
 result['jobs'].append(item)
result['all_controls_complete']=len(result['jobs'])==2 and all(j['complete'] for j in result['jobs'])
print(json.dumps(result))
'''
    compile(code, 'read_only_matched_ablation_audit.py', 'exec')
    return code


def main():
    receipt = json.loads((ROOT / 'artifacts' / (NAME + '.deployment.json')).read_text())
    recovery_path = ROOT / 'artifacts/lt_soups_recovery_20261208.deployment.json'
    if recovery_path.exists():
        recovery = json.loads(recovery_path.read_text())
        for job in receipt['jobs']:
            if job['kind'] == 'full_train':
                job.update(original_failed_job_id=job['job_id'], job_id=recovery['job_id'],
                           source=recovery['source'], output=recovery['output'],
                           log='/datastore/binhvp/DinhThienPhuc/logs/' + recovery['name'] + '_' + recovery['job_id'] + '.out',
                           error_log='/datastore/binhvp/DinhThienPhuc/logs/' + recovery['name'] + '_' + recovery['job_id'] + '.err')
    report, attempts = query(remote_code(receipt))
    report['ssh_attempts'] = attempts
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder = ROOT / 'outputs' / ('lt_soups_matched_ablations_audit_' + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / 'verified_status_and_results.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(path), 'queue': report['queue'], 'accounting': report['accounting'],
        'all_controls_complete': report['all_controls_complete'],
        'jobs': [{k: j.get(k) for k in ('kind','job_id','complete','seeds','audited_results','error_log_tail')}
                 for j in report['jobs']]}), flush=True)


if __name__ == '__main__':
    main()
