"""Resume-compatible Slurm wall-time control; does not modify inference rules."""
import json
import os
from pathlib import Path
import subprocess
import time


def ensure_plan(directory,proposed,compatibility):
    path=Path(directory)/'plan.json'
    if not path.exists():return proposed
    prior=json.loads(path.read_text())
    if prior==proposed:return proposed
    old=prior.get('source_sha256');new=proposed.get('source_sha256')
    pairs=json.loads(Path(compatibility).read_text()) if Path(compatibility).exists() else []
    old_protocol={k:v for k,v in prior.items() if k!='source_sha256'}
    new_protocol={k:v for k,v in proposed.items() if k!='source_sha256'}
    if old_protocol!=new_protocol or not any(p['old']==old and p['new']==new for p in pairs):
        raise ValueError('Resume protocol changed; source migrations cannot change model, data or decoding')
    note=Path(directory)/'compatible_resume_implementation.json'
    note.write_text(json.dumps({'original_source_sha256':old,'current_source_sha256':new,
        'policy':'Only wall-time and resume control changed; preserve original journal fingerprint'},indent=2))
    return prior


def requeue_if_due(began,output,completed,model_key):
    budget=int(os.environ.get('GEO_VLM_BUDGET_SECONDS','216000'))
    if budget<300:raise ValueError('A wall-time budget shorter than five minutes is not permitted')
    if time.monotonic()-began<budget:return
    job=os.environ.get('SLURM_JOB_ID','')
    name=os.environ.get('SLURM_JOB_NAME','')
    if not job.isdigit() or name!='geo_'+model_key+'_eva':
        raise RuntimeError('Reached time budget outside the expected Slurm job; journal remains resumable')
    value={'job_id':job,'model':model_key,'completed':completed,
           'reason':'Requeue own job before the 71-hour wall limit; resume committed journal',
           'timestamp_unix':time.time()}
    path=Path(output)/'budget_requeue.json'
    with path.open('w') as f:
        json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps({'stage':'self_requeue',**value}),flush=True)
    result=subprocess.run(['scontrol','requeue',job],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError('Slurm refused self-requeue: '+result.stderr)
    # Slurm terminates this batch and restarts its script with the same job ID.
    # Never return success for an incomplete evaluation before termination.
    while True:time.sleep(1)
