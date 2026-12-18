"""Add safe self-requeue to long VLM runs without changing model predictions."""
import base64,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipts=[json.loads((root/'artifacts'/name).read_text()) for name in (
    'geobench_vlm_deployment.json','geobench_internvl_deployment.json','geobench_gaea_deployment.json')]
helper=base64.b64encode((root/'geofusion/geobench_budget.py').read_bytes()).decode()
test=base64.b64encode((root/'tests/test_geobench_budget.py').read_bytes()).decode()
result=h.remote_python(f'''
from pathlib import Path
import json,base64,hashlib,subprocess
root=Path({h.REMOTE_ROOT!r}).resolve();changes=[]
for receipt in {receipts!r}:
 source=Path(receipt['source']).resolve();assert source.is_relative_to(root)
 path=source/'geofusion/geobench_vlm.py';text=path.read_text();old=hashlib.sha256(path.read_bytes()).hexdigest()
 history=source/'source_history';history.mkdir(exist_ok=True)
 original=history/('geobench_vlm_'+old+'.py')
 if not original.exists():original.write_bytes(path.read_bytes())
 before="""    if (a.output/'plan.json').exists() and load_json(a.output/'plan.json')!=plan:
        raise ValueError('Resume plan changed')
    atomic_json(a.output/'plan.json',plan)"""
 after="""    from .geobench_budget import ensure_plan,requeue_if_due
    plan=ensure_plan(a.output,plan,Path(__file__).with_name('geobench_source_compatibility.json'))
    atomic_json(a.output/'plan.json',plan)"""
 assert text.count(before)==1;text=text.replace(before,after)
 before='            if i in found:continue'+chr(10)+'            image=mask_interface(raw[i][0])'
 after='            if i in found:continue'+chr(10)+"            requeue_if_due(began,a.output,len(found),spec['key'])"+chr(10)+'            image=mask_interface(raw[i][0])'
 assert text.count(before)==1;text=text.replace(before,after);compile(text,str(path),'exec')
 path.write_text(text);new=hashlib.sha256(path.read_bytes()).hexdigest()
 helper=source/'geofusion/geobench_budget.py';helper.write_bytes(base64.b64decode({helper!r}))
 compatibility=source/'geofusion/geobench_source_compatibility.json'
 compatibility.write_text(json.dumps([{{'old':old,'new':new,'reason':'Wall-time requeue only; no changes to prompt, preprocessing, model, decoding, parsing or metrics'}}],indent=2))
 test=source/'tests/test_geobench_budget.py';test.write_bytes(base64.b64decode({test!r}))
 marker=source/'snapshot_sha256.json';state=json.loads(marker.read_text());assert state['geofusion/geobench_vlm.py']==old
 for file in (path,helper,compatibility,test,original):state[file.relative_to(source).as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
 marker.write_text(json.dumps(state,indent=2))
 changes.append({{'source':str(source),'old':old,'new':new,'budget_seconds':216000}})
subprocess.run([str(root/'envs/foundation_v3/bin/python'),'-m','pytest','-q','tests/test_geobench_budget.py','tests/test_geobench_journal.py'],cwd=source,check=True)
print(json.dumps({{'changes':changes,'policy':'Keep same Slurm job IDs and dependency graph; resume original journal'}}))
''',timeout=180)
(root/'artifacts/geobench_budget_patch.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
