import ast,hashlib,json
from pathlib import Path
import requests
out=Path(__file__).resolve().parent/'primary_sources'
for key in ('internvl1','internvl4','internvl8'):
 meta=json.loads((out/f'{key}_metadata.json').read_text())
 checks={};calls=[];imports=set()
 for filename in meta['siblings']:
  if not filename.endswith('.py'):continue
  r=requests.get(f'https://huggingface.co/{meta["repo"]}/resolve/{meta["revision"]}/{filename}',timeout=60)
  r.raise_for_status();data=r.content
  (out/(key+'_'+filename.replace('/','__'))).write_bytes(data)
  checks[filename]=hashlib.sha256(data).hexdigest()
  tree=ast.parse(data)
  for node in ast.walk(tree):
   if isinstance(node,ast.Import):imports.update(n.name for n in node.names)
   if isinstance(node,ast.ImportFrom):imports.add(node.module or '')
   if isinstance(node,ast.Call):
    fun=ast.unparse(node.func)
    if any(word in fun for word in ('exec','eval','system','Popen','run','request','url','socket','remove','unlink','load')):
     calls.append({'file':filename,'line':node.lineno,'call':fun})
 report={'key':key,'repo':meta['repo'],'revision':meta['revision'],'sha256':checks,
         'imports':sorted(imports),'review_calls':calls}
 (out/(key+'_source_review.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)
