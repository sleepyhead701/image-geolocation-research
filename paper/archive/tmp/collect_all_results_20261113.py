from pathlib import Path
import json
import sys

ROOT=Path('F:/geoguessr')
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python

output=ROOT/'tmp/results_all_20261113'
output.mkdir(parents=True,exist_ok=True)
result=remote_python('''
from pathlib import Path
import csv,hashlib,json
root=Path('/datastore/binhvp/DinhThienPhuc')
runs=root/'runs'
records=[]
for path in sorted(runs.rglob('*')):
 if not path.is_file():continue
 if path.name in ('test_mean_std.csv','comparison.csv','test_summary.csv','suite_summary.csv'):
  with path.open() as f: content=list(csv.DictReader(f))
  records.append({'kind':'csv','path':path.relative_to(root).as_posix(),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'content':content})
 elif path.name=='metrics.json' and not any(part in ('val','validation') for part in path.parts):
  content=json.loads(path.read_text())
  if isinstance(content,dict) and content.get('samples',0)>=7000:
   records.append({'kind':'metrics','path':path.relative_to(root).as_posix(),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'content':content})
print(json.dumps({'root':str(root),'run_directories':[p.name for p in sorted(runs.iterdir()) if p.is_dir()],
                  'records':records}))
''',timeout=180)
(output/'remote_sources.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'run_directories':result['run_directories'],'files':len(result['records']),
                  'summaries':[{'path':r['path'],'rows':len(r['content'])} for r in result['records'] if r['kind']=='csv'],
                  'metrics':sum(r['kind']=='metrics' for r in result['records'])},ensure_ascii=False))
