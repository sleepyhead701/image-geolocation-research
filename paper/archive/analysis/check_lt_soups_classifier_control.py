"""Read-only status and independent five-metric prediction audit for the control."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
import check_four_jobs_20261201 as checker
from check_clahe_ltsoups_results import query


def main():
    receipt_path = ROOT/'artifacts/lt_soups_classifier_tau05_20261203_140354.deployment.json'
    receipt = json.loads(receipt_path.read_text())
    jobs = [{'method': 'lt_classifier_control', **{k: receipt[k] for k in
             ('job_id', 'source', 'output', 'log', 'error_log')}}]
    code = checker.REMOTE.replace('jobs='+repr(checker.jobs)+'\n', 'jobs='+repr(jobs)+'\n')
    code = code.replace("if job['method']!='linear_ce':assert sets==baseline_sets[seed]",
                        "if job['method']=='clahe':assert sets==baseline_sets[seed]")
    extra = r'''
job=result['jobs'][0];output=Path(job['output'])
job['seeds']=[]
plan=read_json(output/'experiment.json')
assert plan['changed_fields']==['classifier.tau']
original_config=read_json(Path(plan['source_run'])/'experiment.json')['config']
original_config['classifier']['tau']=.5
assert plan['config']==original_config,'Another training setting changed'
for seed in (406,407,408):
 d=output/f'seed_{seed}'
 entry={'seed':seed,'training_complete':(d/'training_complete.json').exists()}
 p=d/'classifier/training_complete.json'
 if p.exists():
  entry['classifier']=read_json(p)
  assert sha(d/'classifier/best.pt')==entry['classifier']['checkpoint_sha256']
  assert entry['classifier']['spec']['config']['tau']==.5
  history=read_csv(d/'classifier/history.csv')
  assert len(history)==100 and int(history[-1]['epoch'])==100
  entry['epochs_run']=len(history)
 if entry['training_complete']:
  done=read_json(d/'training_complete.json')
  assert sha(d/'inference.pt')==done['inference_sha256']
 job['seeds'].append(entry)
 if (seed,'classifier_tau05_global') in pools and (seed,'classifier_tau05_fixed_rerank') in pools:
  assert pools[(seed,'classifier_tau05_global')]==pools[(seed,'classifier_tau05_fixed_rerank')]
if job['complete']:
 complete=read_json(output/'complete.json')
 assert complete['all_three_seeds_complete'] and complete['original_inputs_unchanged']
 assert complete['test_used_for_selection'] is False and complete['reranker_retrained'] is False
 assert complete['training_runs']==3 and all(s['training_complete'] for s in job['seeds'])
 job['control_checks']={k:complete[k] for k in ('all_three_seeds_complete','original_inputs_unchanged',
  'test_used_for_selection','reranker_retrained','rerank_top5_preserved','source_artifacts_verified_unchanged')}
 protected=read_json(output/'protected_source_inventory.json')
 for relative,prior in protected.items():
  p=Path(plan['source_run'])/relative;stat=p.stat()
  assert sha(p)==prior['sha256'] and stat.st_size==prior['bytes'] and stat.st_mtime_ns==prior['mtime_ns'],relative
 job['control_checks']['independently_verified_old_files_unchanged']=len(protected)
 job['control_checks']['independently_verified_old_checkpoints_unchanged']=sum(p.endswith('.pt') for p in protected)
 job['reference_summary']=complete['results'][:4]
'''
    code = code.replace('print(json.dumps(result))', extra+'\nprint(json.dumps(result))')
    result, attempts = query(code)
    result['ssh_attempts'] = attempts
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder = ROOT/'outputs'/('lt_classifier_control_audit_'+stamp)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'verified_status_and_results.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    job = result['jobs'][0]
    print(json.dumps({'path': str(path), 'queue': result['queue'], 'accounting': result['accounting'],
                      'complete': job['complete'], 'seeds': [
                          {'seed': s['seed'], 'training_complete': s['training_complete'],
                           'epochs_run': s.get('epochs_run'),
                           'chosen_epoch': s.get('classifier', {}).get('epoch'),
                           'val_macro_f1': s.get('classifier', {}).get('val_macro_f1')}
                          for s in job['seeds']],
                      'audited_results': {k:v['statistics'] for k,v in job.get('audited_results',{}).items()},
                      'checks': job.get('control_checks'), 'error_log_tail': job.get('error_log_tail'),
                      'log_tail': job.get('log_tail','')[-2000:]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
