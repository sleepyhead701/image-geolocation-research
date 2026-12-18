"""Read-only HPC snapshot; preserve and verify original result-file hashes."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path('F:/geoguessr')
sys.path.insert(0, str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python

payload = remote_python('''
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,subprocess
root=Path('/datastore/binhvp/DinhThienPhuc')
job_runs={'65542':'streetclip_linear_la_rerank_20261119_194450',
          '65755':'streetclip_xai_rerank_20261119_200509'}
result={'observed_utc':datetime.now(timezone.utc).isoformat(),'files':[],'runs':{}}
for job,name in job_runs.items():
 p=root/'runs'/name
 result['runs'][job]={'path':str(p),'exists':p.exists(),'complete':(p/'complete.json').is_file()}
 if not p.exists():continue
 paths=[*p.glob('*.json'),*p.glob('*.csv'),*p.glob('seed_*/test_replay.json'),
        *p.glob('seed_*/*/test/metrics.json'),*p.glob('seed_*/*/test/per_class.csv'),
        *p.glob('grid/*/seed_*/training_complete.json')]
 for path in sorted(set(paths)):
  b=path.read_bytes()
  result['files'].append({'job':job,'relative':path.relative_to(p).as_posix(),
    'source':str(path),'sha256':hashlib.sha256(b).hexdigest(),'text':b.decode('utf8')})
r=subprocess.run(['sacct','-j','65542,65755','--format=JobID,JobName%24,State,Elapsed,Start,End,ExitCode','-P'],
 capture_output=True,text=True,check=True)
result['accounting']=r.stdout
q=subprocess.run(['squeue','-h','-j','65542,65755','-o','%i|%T|%M|%R'],capture_output=True,text=True,check=True)
result['queue']=q.stdout
print(json.dumps(result))
''', timeout=90)
for record in payload['files']:
    run_name = Path(payload['runs'][record['job']]['path']).name
    target = ROOT/'output/analysis'/run_name/record['relative']
    target.parent.mkdir(parents=True, exist_ok=True)
    data = record['text'].encode('utf8')
    assert hashlib.sha256(data).hexdigest() == record['sha256']
    target.write_bytes(data)
evidence = {k: v for k, v in payload.items() if k != 'files'}
evidence['files'] = [{k:v for k,v in r.items() if k != 'text'} for r in payload['files']]
target = ROOT/'output/analysis/streetclip_linear_la_rerank_20261119_194450/download_verification.json'
target.write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf8')
print(json.dumps({'files':len(payload['files']), **{k:v for k,v in evidence.items() if k != 'files'}}, indent=2))
new = ROOT/'output/analysis/streetclip_linear_la_rerank_20261119_194450'
for name in ('selected_by_validation.json','test_mean_std.csv','comparison_five_metrics.csv',
             'tail_precision_recall.csv','paired_changes.csv','rerank_validation_mean_std.csv'):
    print('\n'+name+'\n'+(new/name).read_text(encoding='utf8'))
