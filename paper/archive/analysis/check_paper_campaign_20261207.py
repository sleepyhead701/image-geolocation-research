"""One read-only status snapshot of the submitted campaign; never submits jobs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hpc"))
from deploy_gated_v2 import remote_python


def main():
    receipt = json.loads((ROOT / "artifacts/paper_campaign_20261207_deployment.json").read_text())
    code = f'''
from pathlib import Path
import json,subprocess
source=Path({receipt["source"]!r});output=Path({receipt["output"]!r})
config=json.loads((source/'campaign.json').read_text())
result={{'checked_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'source':str(source),'output':str(output),'tasks':[],'phases':{{}},'jobs':{{}}}}
for phase in ('prepare','evaluate'):
 p=output/(phase+'_status.json')
 result['phases'][phase]=json.loads(p.read_text()) if p.exists() else None
for job in {receipt["jobs"]!r}:
 r=subprocess.run(['scontrol','show','job','-o',job['job_id']],capture_output=True,text=True)
 result['jobs'][job['phase']]={{'job_id':job['job_id'],'returncode':r.returncode,'description':r.stdout,'stderr':r.stderr}}
 if r.returncode:
  result['jobs'][job['phase']]['accounting']=subprocess.check_output(['sacct','-j',job['job_id'],'--noheader','--parsable2','--format=JobID,State,Elapsed,ExitCode'],text=True)
for task in config['tasks']:
 p=Path(task['output'])
 entry={{'key':task['key'],'output':str(p),'complete_marker':(p/'complete.json').exists(),'metrics':None,'prediction_rows':0}}
 m=p/'metrics.json'
 if m.exists():
  value=json.loads(m.read_text())
  entry['metrics']={{k:value.get(k) for k in ('samples','top1_accuracy','top5_accuracy','macro_f1_supported','cohorts_by_unique_image_count','manifest_sha256')}}
 elif (p/'test_mean_std.csv').exists():
  import csv
  with (p/'test_mean_std.csv').open() as f:entry['mean_std']=list(csv.DictReader(f))
 journal=p/'predictions.jsonl'
 if journal.exists():
  with journal.open('rb') as f:entry['prediction_rows']=sum(1 for _ in f)
 for phase in ('prepare','evaluate'):
  state=result['phases'][phase]
  entry[phase]=state['tasks'].get(task['key']) if state else None
 result['tasks'].append(entry)
print(json.dumps(result))
'''
    result = remote_python(code, timeout=45)
    target = ROOT / "outputs/paper_pipeline_survey_20261207/latest_status.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for phase, item in result["jobs"].items():
        print(phase, item["job_id"], item["description"].strip() or item.get("accounting", "").strip())
    for item in result["tasks"]:
        status = (item["evaluate"] or {}).get("status", "not_started")
        print(item["key"], status, item["prediction_rows"], "/ 7504")


if __name__ == "__main__":
    main()
