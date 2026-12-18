"""Independent raw-prediction, validation-selection and preservation audit."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import check_four_jobs_20261201 as checker
from check_clahe_ltsoups_results import query


def main():
    receipt_path=max(ROOT.glob('artifacts/lt_soups_tau05_reranker_*.deployment.json'))
    receipt=json.loads(receipt_path.read_text())
    jobs=[{'method':'lt_reranker_retrain',**{k:receipt[k] for k in ('job_id','source','output','log','error_log')}}]
    code=checker.REMOTE.replace('jobs='+repr(checker.jobs)+'\n','jobs='+repr(jobs)+'\n')
    code=code.replace("if job['method']!='linear_ce':assert sets==baseline_sets[seed]",
                      "if job['method']=='clahe':assert sets==baseline_sets[seed]")
    extra=r'''
job=result['jobs'][0];output=Path(job['output']);plan=read_json(output/'experiment.json')
original_plan=read_json(Path(plan['classifier_run'])/'experiment.json')
assert plan['config']==original_plan['config']
assert plan['classifier_training_runs']==0 and plan['encoder_training_runs']==0
job['seeds']=[]
for seed in (406,407,408):
 d=output/f'seed_{seed}';p=d/'local/training_complete.json'
 row={'seed':seed,'training_complete':(d/'training_complete.json').exists()}
 if p.exists():
  local=read_json(p);row['local']=local
  assert local['spec']['config']==plan['config']['reranker']
  assert local['weight'] in plan['lambda_grid']
  assert sha(d/'local/best.pt')==local['checkpoint_sha256']
  history=read_csv(d/'local/validation_history.csv')
  assert len(history)==61 and int(history[-1]['epoch'])==60
  best=max(history,key=lambda r:(float(r['val_macro_f1']),float(r['val_top1']),-float(r['weight']),-int(r['epoch'])))
  assert int(best['epoch'])==local['epoch'] and float(best['weight'])==local['weight']
  for key in ('val_macro_f1','val_top1'):assert abs(float(best[key])-local[key])<1e-12
  row['epochs_run']=60
 if row['training_complete']:
  done=read_json(d/'training_complete.json')
  assert sha(d/'inference.pt')==done['inference_sha256']
 job['seeds'].append(row)
 if (seed,'classifier_tau05_retrained_rerank') in pools:
  assert pools[(seed,'classifier_tau05_retrained_rerank')]==pools[(seed,'classifier_tau05_global')]
  old=Path(plan['classifier_run'])/f'seed_{seed}/classifier_tau05_global/test'
  old_audit,old_sets=audit(old)
  assert old_sets==pools[(seed,'classifier_tau05_global')]
  before={r['relative_path']:r['predicted_label'] for r in read_csv(old/'predictions.csv')}
  after={r['relative_path']:r['predicted_label'] for r in read_csv(d/'classifier_tau05_global/test/predictions.csv')}
  assert before==after
if job['complete']:
 complete=read_json(output/'complete.json')
 assert complete['all_three_seeds_complete'] and complete['original_inputs_unchanged']
 assert complete['test_used_for_selection'] is False and complete['reranker_retrained']
 assert complete['classifier_retrained'] is False and complete['encoder_retrained'] is False
 assert complete['training_runs']==3 and all(s['training_complete'] for s in job['seeds'])
 job['retrain_checks']={k:complete[k] for k in ('all_three_seeds_complete','original_inputs_unchanged',
  'test_used_for_selection','reranker_retrained','classifier_retrained','encoder_retrained',
  'rerank_top5_preserved','global_replay_passed','protected_artifact_counts')}
 protected=read_json(output/'protected_input_inventory.json');counts={};checkpoints=0
 for name,values in protected.items():
  for relative,prior in values.items():
   p=Path(plan[name])/relative;s=p.stat()
   assert sha(p)==prior['sha256'] and s.st_size==prior['bytes'] and s.st_mtime_ns==prior['mtime_ns'],str(p)
  counts[name]=len(values);checkpoints+=sum(p.endswith('.pt') for p in values)
 job['retrain_checks']['independently_verified_old_files_unchanged']=counts
 job['retrain_checks']['independently_verified_old_checkpoints_unchanged']=checkpoints
 job['reference_summary']=complete['results'][:-1]
'''
    code=code.replace('print(json.dumps(result))',extra+'\nprint(json.dumps(result))')
    report,attempts=query(code);report['ssh_attempts']=attempts
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder=ROOT/'outputs'/('lt_reranker_retrain_audit_'+stamp);folder.mkdir(parents=True,exist_ok=False)
    path=folder/'verified_status_and_results.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    job=report['jobs'][0]
    print(json.dumps({'path':str(path),'job_id':job['job_id'],'queue':report['queue'],
        'accounting':report['accounting'],'complete':job['complete'],
        'seeds':[{'seed':s['seed'],'training_complete':s['training_complete'],'epochs_run':s.get('epochs_run'),
                  'chosen_epoch':s.get('local',{}).get('epoch'),'lambda':s.get('local',{}).get('weight'),
                  'val_macro_f1':s.get('local',{}).get('val_macro_f1')} for s in job['seeds']],
        'audited_results':{k:v['statistics'] for k,v in job.get('audited_results',{}).items()},
        'checks':job.get('retrain_checks'),'error_log_tail':job.get('error_log_tail'),
        'log_tail':job.get('log_tail','')[-1800:]},ensure_ascii=False))


if __name__=='__main__':main()
