"""Read-only refresh of project Slurm state and previously audited metrics."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'hpc'))
from deploy_gated_v2 import remote_python

old=ROOT/'analysis/report_after_xai_20261211'
audits=[]
for name in ['independent_prediction_audit.json','independent_osv_audit.json']:
    audits += json.loads((old/name).read_text(encoding='utf-8'))['results']
expected={x['path']:x['metrics_sha256'] for x in audits}
code=r'''
import csv,hashlib,io,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
expected=json.load(sys.stdin)
cutoff=datetime.fromisoformat('2026-12-10T17:36:18.788787+00:00').timestamp()
columns=['JobIDRaw','JobName%100','State','ExitCode','Submit','Start','End','Elapsed','WorkDir%400','SubmitLine%1800']
result=subprocess.run(['sacct','-X','-D','-n','-P','-u','binhvp','-S','2026-12-10T00:00:00','--format='+','.join(columns)],capture_output=True,text=True,check=True,timeout=45)
keys=[x.split('%')[0] for x in columns];jobs=[]
for line in result.stdout.splitlines():
    values=line.split('|')
    if len(values)<len(keys):continue
    row=dict(zip(keys,values));scope=row['WorkDir']+' '+row['SubmitLine']
    if any(p in scope for p in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']) and row['JobName'].startswith(('phuc','geo_')):
        jobs.append(row)
changed=[]
for path,wanted in expected.items():
    p=Path(path)
    actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    if actual!=wanted:changed.append({'path':path,'expected':wanted,'actual':actual})
recent=[]
for directory,dirs,files in os.walk('/datastore/binhvp/DinhThienPhuc/runs'):
    dirs[:]=[d for d in dirs if d not in {'features','cache','models','.git','__pycache__'}]
    for name in files:
        if name not in {'metrics.json','test_mean_std.csv','complete.json','ablation_complete.json'}:continue
        p=Path(directory)/name
        if p.stat().st_mtime>cutoff:recent.append({'path':str(p),'modified_utc':datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat()})
held=subprocess.run(['scontrol','show','job','308698','-o'],capture_output=True,text=True,check=True,timeout=20).stdout
assert '/datastore/binhvp/DinhThienPhuc' in held
fields=dict(s.split('=',1) for s in held.split() if '=' in s)
print(json.dumps({'checked_at_utc':datetime.now(timezone.utc).isoformat(),'jobs_since_dec10':jobs,'audited_metrics_rechecked':len(expected),'changed_metrics':changed,'new_or_modified_result_artifacts_since_report':recent,'held_random_current':{k:fields.get(k) for k in ['JobId','JobState','Reason']},'read_only':True}))
'''
payload=HERE/'expected_metric_hashes.json'
payload.write_text(json.dumps(expected),encoding='utf-8')
with payload.open('rb') as stream:
    result=remote_python(code,stdin=stream,timeout=90)
(HERE/'fresh_server_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
