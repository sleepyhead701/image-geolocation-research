"""Read-only SSH fallback and prediction audit; never retries a mutation.

Uses the existing key and pinned known_hosts. A separate local dependency
directory leaves the training environment and SSH configuration unchanged.
"""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import shlex
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tmp/hpc_ssh_deps_20261202'))
sys.path.insert(0,str(ROOT/'analysis'))
import paramiko
import check_four_jobs_20261201 as checker


def query(code):
    key=paramiko.Ed25519Key.from_private_key_file(str(Path.home()/'.ssh/id_ed25519'))
    attempts=[]
    for attempt in range(1,4):
        client=paramiko.SSHClient()
        client.load_system_host_keys(str(Path.home()/'.ssh/known_hosts'))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        began=time.monotonic()
        try:
            client.connect('hpc.example.invalid',port=22,username='binhvp',pkey=key,
                allow_agent=False,look_for_keys=False,timeout=15,banner_timeout=15,auth_timeout=20)
            attempts.append({'attempt':attempt,'authenticated':True,'seconds':time.monotonic()-began})
            print(json.dumps({'stage':'ssh_authenticated','client':'paramiko','attempt':attempt}),flush=True)
            command=('cd /datastore/binhvp/DinhThienPhuc && '
                'source projects/geoguessr/hpc/environment.sh </dev/null && python3 -c '+shlex.quote(code))
            stdin,stdout,stderr=client.exec_command(command,timeout=180)
            stdout.channel.settimeout(180)
            output=stdout.read().decode('utf-8');error=stderr.read().decode('utf-8')
            status=stdout.channel.recv_exit_status()
            if status:raise RuntimeError('Read-only remote audit failed: '+error+'\n'+output)
            report=json.loads(output.strip().splitlines()[-1])
            return report,attempts
        except (paramiko.AuthenticationException,paramiko.SSHException,OSError) as error:
            attempts.append({'attempt':attempt,'authenticated':False,'seconds':time.monotonic()-began,
                             'error_type':type(error).__name__,'error':str(error)})
            print(json.dumps({'stage':'ssh_retry','attempt':attempt,'error':str(error)}),flush=True)
            if attempt==3:raise RuntimeError(json.dumps(attempts)) from error
            time.sleep(3)
        finally:
            client.close()


if __name__=='__main__':
    paths={'clahe':'streetclip_clahe_recovery_20261201_112323.deployment.json',
           'ltsoups':'lt_soups_geolocation_20261201_171212.deployment.json'}
    receipts={method:json.loads((ROOT/'artifacts'/name).read_text()) for method,name in paths.items()}
    jobs=[{'method':method,**{key:receipt[key] for key in ('job_id','source','output','log','error_log')}}
          for method,receipt in receipts.items()]
    code=checker.REMOTE.replace('jobs='+repr(checker.jobs)+'\n','jobs='+repr(jobs)+'\n')
    code=code.replace("if job['method']!='linear_ce':assert sets==baseline_sets[seed]",
                      "if job['method']=='clahe':assert sets==baseline_sets[seed]")
    extra=r'''
for item in result['jobs']:
 output=Path(item['output'])
 item['seeds']=[]
 if item['method']=='ltsoups':
  for seed in (406,407,408):
   folder=output/f'seed_{seed}'
   members=[]
   for cap in (64,256,1024):
    for branch in (0,1):
     member=folder/f'members/cap_{cap}_member_{branch}'
     entry={'cap':cap,'branch':branch,
      'warmup_complete':(member/'warmup/training_complete.json').exists(),
      'finetune_complete':(member/'finetune/training_complete.json').exists()}
     for stage in ('warmup','finetune'):
      path=member/stage/'history.csv'
      if path.exists():
       rows=read_csv(path);entry[stage+'_last_epoch']=rows[-1] if rows else None
     members.append(entry)
   entry={'seed':seed,'members':members,
    'finetunes_complete':sum(m['finetune_complete'] for m in members),
    'training_complete':(folder/'training_complete.json').exists(),
    'classifier_complete':(folder/'classifier/training_complete.json').exists(),
    'local_complete':(folder/'local/training_complete.json').exists()}
   if (folder/'features/progress.json').exists():entry['feature_progress']=read_json(folder/'features/progress.json')
   if (folder/'training_complete.json').exists():
    meta=read_json(folder/'training_complete.json')
    assert sha(folder/'inference.pt')==meta['inference_sha256']
   item['seeds'].append(entry)
  measured=item.get('audited_results',{})
  for seed in (406,407,408):
   paths=[output/f'seed_{seed}/{v}/test/predictions.csv' for v in ('ltsoups_global','ltsoups_rerank')]
   if all(path.exists() for path in paths):
    sets=[]
    for path in paths:
     sets.append({r['relative_path']:frozenset(json.loads(r['top5_labels'])) for r in read_csv(path)})
    assert sets[0]==sets[1],'LT-Soups rerank changed its own global Top-5'
  if item['complete']:
   complete=read_json(output/'complete.json')
   assert complete['all_three_seeds_complete'] and complete['original_baseline_unchanged']
   assert complete['test_used_for_selection'] is False
   item['lt_completion_checks']={k:complete[k] for k in
     ('all_three_seeds_complete','original_baseline_unchanged','test_used_for_selection','rerank_top5_preserved')}
   assert all(seed['training_complete'] and seed['finetunes_complete']==6 for seed in item['seeds'])
 else:
  for seed in (406,407,408):
   item['seeds'].append({'seed':seed,'heads':{v:(output/f'train/{v}/seed_{seed}/training_complete.json').exists()
       for v in ('original_crops_retrained','clahe_crops')}})
'''
    code=code.replace('print(json.dumps(result))',extra+'\nprint(json.dumps(result))')
    report,attempts=query(code)
    report['ssh_diagnostic']={'client':'paramiko '+paramiko.__version__,'attempts':attempts,
        'existing_key_unchanged':True,'host_key_verification':'known_hosts with RejectPolicy',
        'ssh_configuration_changed':False,'jobs_or_old_data_modified':False}
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    folder=ROOT/'outputs'/('clahe_ltsoups_audit_'+stamp);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'verified_status_and_results.json'
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'path':str(path),'checked_at_utc':report['checked_at_utc'],
        'queue':report['queue'],'accounting':report['accounting'],'baseline':report['baseline']['statistics'],
        'ssh':report['ssh_diagnostic'],'jobs':[{key:item.get(key) for key in
            ('method','job_id','complete','seeds','training_progress','cache_progress','validation_selection',
             'audited_results','error_log_tail','log_tail')} for item in report['jobs']]},ensure_ascii=False))
