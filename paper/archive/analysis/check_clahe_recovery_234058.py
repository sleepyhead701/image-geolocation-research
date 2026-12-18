"""Read-only Slurm and five-metric audit for CLAHE recovery job 234058."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import check_four_jobs_20261201 as checker


def main():
    receipt = json.loads((ROOT/'artifacts/streetclip_clahe_recovery_20261201_112323.deployment.json').read_text())
    job = {'method':'clahe',**{key:receipt[key] for key in ('job_id','source','output','log','error_log')}}
    remote = checker.REMOTE.replace('jobs='+repr(checker.jobs)+'\n','jobs='+repr([job])+'\n')
    assert 'jobs='+repr([job])+'\n' in remote
    extra = r'''
output=Path(jobs[0]['output'])
reused=output/'reused_clahe_seed_406.json'
result['reused_seed_406']=read_json(reused) if reused.exists() else None
if result['reused_seed_406']:
 cached=result['reused_seed_406']
 assert cached['read_only'] and not cached['reextracted'] and cached['images']==49996
 assert sha(Path(cached['path']))==cached['sha256']==EXPECTED_406
 result['reused_seed_406']['feature_hash_rechecked']=True
result['head_completion']=[]
for variant in ('original_crops_retrained','clahe_crops'):
 for seed in (406,407,408):
  directory=output/f'train/{variant}/seed_{seed}'
  marker=directory/'training_complete.json'
  item={'seed':seed,'variant':variant,'complete':marker.exists()}
  if marker.exists():
   meta=read_json(marker)
   assert sha(directory/'best.pt')==meta['checkpoint_sha256']
   item['metadata']=meta
   item['best_checkpoint_hash_rechecked']=True
  result['head_completion'].append(item)
if result['jobs'][0]['complete']:
 assert all(row['complete'] for row in result['head_completion'])
 assert result['jobs'][0]['completion_checks']['training_runs']==6
 assert len(result['jobs'][0]['training_progress'])==6
 for row in result['jobs'][0]['training_progress']:assert int(row['last']['epoch'])==60
'''.replace('EXPECTED_406',repr(receipt['reused_cache']['sha256']))
    remote=remote.replace('print(json.dumps(result))',extra+'\nprint(json.dumps(result))')
    report=checker.remote_python(remote,timeout=240)
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder=ROOT/'outputs'/('clahe_234058_audit_'+stamp)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'verified_status_and_results.json'
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    compact={'path':str(path),'checked_at_utc':report['checked_at_utc'],
        'queue':report['queue'],'accounting':report['accounting'],
        'baseline':report['baseline']['statistics'],
        'reused_seed_406':report['reused_seed_406'],
        'head_completion':[{'seed':row['seed'],'variant':row['variant'],'complete':row['complete']}
                           for row in report['head_completion']],
        'job':{key:report['jobs'][0].get(key) for key in ('complete','completion_checks',
            'training_progress','cache_progress','validation_selection','audited_results','error_log_tail')}}
    print(json.dumps(compact,ensure_ascii=False))


if __name__=='__main__':
    main()
