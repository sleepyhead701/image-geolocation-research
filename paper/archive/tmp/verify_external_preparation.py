from pathlib import Path
import json
import sys

ROOT=Path('F:/geoguessr')
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python

result=remote_python('''
from pathlib import Path
from datetime import datetime,timezone
import json,subprocess
root=Path('/datastore/binhvp/DinhThienPhuc')
data=root/'data/external_osv5m_cff33609b56b'
prepared=root/'runs/external_osv5m_prepare_20261119'
value={'observed_utc':datetime.now(timezone.utc).isoformat(),
 'downloads':json.loads((data/'downloads_verified.json').read_text()),
 'metadata':json.loads((data/'metadata_summary.json').read_text()),
 'prepared_complete':(prepared/'complete.json').exists()}
if value['prepared_complete']:
 value['preparation']=json.loads((prepared/'complete.json').read_text())
r=subprocess.run(['sacct','-j','66091','--format=JobID,State,Elapsed,ExitCode','-P'],capture_output=True,text=True,check=True)
value['accounting']=r.stdout
for suffix in ('out','err'):
 path=root/f'logs/external_osv5m_prepare_20261119_66091.{suffix}'
 if path.exists():
  value['log_tail_'+suffix]='\\n'.join(path.read_text(errors='replace').splitlines()[-5:])
print(json.dumps(value))
''')
(ROOT/'analysis/external_osv5m/preparation_status.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ('metadata','downloads','preparation')},indent=2))
print('Downloaded bytes:',sum(v['bytes'] for v in result['downloads']['files'].values()))
if result['prepared_complete']:
 print(json.dumps({k:v for k,v in result['preparation'].items() if k not in ('plan','country_coverage','sha256')}))
