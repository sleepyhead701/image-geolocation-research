import json,sys,base64
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipts=[json.loads((root/'artifacts'/n).read_text()) for n in (
    'geobench_vlm_deployment.json','geobench_internvl_deployment.json','geobench_gaea_deployment.json')]
files={n:base64.b64encode((root/n).read_bytes()).decode() for n in (
    'geofusion/geobench_legacy.py','geofusion/geobench_gps.py','geofusion/geobench_report.py')}
gps=json.loads((root/'artifacts/geobench_gps_deployment.json').read_text())
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
payload=root/'tmp/geobench_loading_payload.json';payload.write_text(json.dumps(files))
stream=payload.open('rb')
result=h.remote_python(f'''
import json,hashlib,base64,sys
from pathlib import Path
files=json.load(sys.stdin)
root=Path({h.REMOTE_ROOT!r}).resolve();changes=[]
for receipt in {receipts!r}:
 source=Path(receipt['source']);path=source/'geofusion/geobench_vlm.py'
 text=path.read_text();old=hashlib.sha256(path.read_bytes()).hexdigest()
 history=source/'source_history';history.mkdir(exist_ok=True);backup=history/('geobench_vlm_'+old+'.py');backup.write_bytes(path.read_bytes())
 assert text.count('model=AutoModelForImageTextToText.from_pretrained(')==1
 text=text.replace('model=AutoModelForImageTextToText.from_pretrained(','model,loading=AutoModelForImageTextToText.from_pretrained(')
 before=next(line for line in text.splitlines() if "attn_implementation='sdpa').eval()" in line)
 indent=before[:len(before)-len(before.lstrip())];base_indent=indent[:-4]
 after=chr(10).join([indent+"attn_implementation='sdpa',output_loading_info=True)",
     base_indent+"if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):",
     base_indent+"    raise ValueError('Pretrained VLM weights did not fully initialize: '+str(loading))",
     base_indent+"atomic_json(a.output/'model_loading_info.json',loading)",
     base_indent+"model=model.eval().requires_grad_(False).to('cuda')"])
 assert text.count(before)==1;text=text.replace(before,after);compile(text,str(path),'exec');path.write_text(text)
 new=hashlib.sha256(path.read_bytes()).hexdigest()
 compatible=source/'geofusion/geobench_source_compatibility.json';pairs=json.loads(compatible.read_text())
 parents={{old}}|{{p['old'] for p in pairs}}|{{p['new'] for p in pairs}}
 pairs += [{{'old':p,'new':new,'reason':'Loading completeness checks only; no inference changes'}} for p in sorted(parents)]
 compatible.write_text(json.dumps(pairs,indent=2))
 legacy=source/'geofusion/geobench_legacy.py';legacy.write_bytes(base64.b64decode(files['geofusion/geobench_legacy.py']))
 snapshot=json.loads((source/'snapshot_sha256.json').read_text())
 for p in (path,compatible,legacy,backup):snapshot[p.relative_to(source).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
 (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2))
 changes.append({{'source':str(source),'old':old,'new':new}})
for source,name in [(Path({gps['source']!r}),'geofusion/geobench_gps.py'),(Path({report['source']!r}),'geofusion/geobench_report.py')]:
 assert source.resolve().is_relative_to(root)
 path=source/name;path.write_bytes(base64.b64decode(files[name]));compile(path.read_text(),str(path),'exec')
 snapshot=json.loads((source/'snapshot_sha256.json').read_text());snapshot[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 (source/'snapshot_sha256.json').write_text(json.dumps(snapshot,indent=2))
print(json.dumps({{'changes':changes,'policy':'Reject partially initialized pretrained weights; preserve compatible journals'}}))
''',stdin=stream,timeout=120)
stream.close()
(root/'artifacts/geobench_loading_checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
