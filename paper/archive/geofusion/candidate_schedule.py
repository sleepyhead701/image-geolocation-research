"""Guard the candidate chain; explicit user override can remove its cooldown."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from contextlib import contextmanager

from .durable_json import atomic_json
from .fulltrain_dense_schedule import fields, run, validate_job

MODES = ('adaptive','ranking','combined')


@contextmanager
def schedule_lock(path):
    with path.open('a+') as stream:
        if os.name=='nt':
            import msvcrt
            stream.seek(0); stream.write('0'); stream.flush(); stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            try: yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield


def accounting(job):
    text=run(['sacct','-X','-P','-j',job,'-S','2026-12-01','--format=JobIDRaw,State,End,WorkDir%300'])
    rows=[r for r in csv.DictReader(io.StringIO(text),delimiter='|') if r['JobIDRaw']==job]
    if len(rows)!=1: raise ValueError('Ambiguous predecessor accounting')
    row=rows[0]
    if not any(p in row['WorkDir'] for p in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):
        raise ValueError('Predecessor is outside the project')
    return row


def earliest_start(previous, minimum_break_seconds, allow_no_break=False):
    if minimum_break_seconds==0 and allow_no_break:
        guard_seconds=0
    elif minimum_break_seconds>=14400:
        guard_seconds=300
    else:
        raise ValueError('Keep a four-hour break unless the user explicitly waives it')
    if previous['State']!='COMPLETED': raise ValueError('Predecessor did not complete')
    return datetime.fromisoformat(previous['End'])+timedelta(seconds=minimum_break_seconds+guard_seconds)


def active_project_jobs():
    result=[]
    for job in run(['squeue','-r','-h','-u','binhvp','-o','%i']).split():
        text=run(['scontrol','show','job','-o',job]); f=fields(text)
        if any(p in text for p in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):
            if f.get('JobState') in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'): result.append(job)
    return result


def check_start(chain,mode):
    current=os.environ.get('SLURM_JOB_ID')
    if current!=chain['jobs'][mode]['job_id']: raise ValueError('Wrong allocation for candidate study')
    validate_job(chain,mode,run(['scontrol','show','job','-o',current]))
    if any(j!=current for j in active_project_jobs()): raise ValueError('Another project job is active')
    i=MODES.index(mode)
    previous=chain['previous_job_id'] if i==0 else chain['jobs'][MODES[i-1]]['job_id']
    earliest=earliest_start(accounting(previous),chain['minimum_break_seconds'],chain.get('user_waived_four_hour_break',False))
    if datetime.now()<earliest: raise ValueError('Required cooldown has not elapsed; do not sleep on a GPU')


def cron_line(chain):
    # Wrapper uses only stdlib and Slurm. It never submits or trains anything.
    return '*/5 * * * * '+chain['source']+'/release_ready.sh # '+chain['cron_tag']


def edit_cron(chain,install):
    p=subprocess.run(['crontab','-l'],capture_output=True,text=True,timeout=20)
    if p.returncode not in (0,1) or (p.returncode==1 and 'no crontab' not in p.stderr.lower()):
        raise RuntimeError('Cannot inspect the user scheduler')
    lines=p.stdout.splitlines(); tag='# '+chain['cron_tag']
    remaining=[line for line in lines if not line.endswith(tag)]
    if install: remaining.append(cron_line(chain))
    payload='\n'.join(remaining)+'\n'
    if remaining:
        subprocess.run(['crontab','-'],input=payload,capture_output=True,text=True,check=True,timeout=20)
    elif p.returncode==0:
        # Preserve an empty crontab; never remove the account's entire crontab.
        subprocess.run(['crontab','-'],input='\n',capture_output=True,text=True,check=True,timeout=20)
    after=subprocess.run(['crontab','-l'],capture_output=True,text=True,timeout=20)
    own=[line for line in after.stdout.splitlines() if line.endswith(tag)]
    if install and own!=[cron_line(chain)]: raise ValueError('Scheduler registration was not retained')
    if not install and own: raise ValueError('Scheduler entry removal failed')
    return {'registered':install,'unrelated_entries_unchanged':remaining[:-1]==[x for x in lines if not x.endswith(tag)] if install else remaining==[x for x in lines if not x.endswith(tag)],
            'prior_crontab_sha256':hashlib.sha256(p.stdout.encode()).hexdigest(),
            'tag':chain['cron_tag'],'new_slurm_jobs_submitted':0,'gpu_used':False}


def release_ready(chain):
    root=Path(chain['output_root']); root.mkdir(parents=True,exist_ok=True)
    with schedule_lock(root/'release_check.lock'):
        receipt={'checked_at_server_local':datetime.now().astimezone().isoformat(),'new_slurm_jobs_submitted':0,'gpu_used':False}
        if datetime.now()>datetime.fromisoformat(chain['expires_at_server_local']):
            edit_cron(chain,False); receipt['status']='expired; remaining jobs stay held'
        else:
            receipt['status']='complete'
            for i,mode in enumerate(MODES):
                job=chain['jobs'][mode]['job_id']; acc=accounting(job); state=acc['State']
                if state=='COMPLETED':
                    done=json.loads((root/mode/'complete.json').read_text())
                    if not done.get('all_three_seeds_complete') or not done.get('old_inputs_unchanged'):
                        raise ValueError('Slurm completion lacks scientific completion')
                    continue
                if state not in ('PENDING','RUNNING','CONFIGURING','COMPLETING'):
                    edit_cron(chain,False); receipt.update(status='stopped after failure',job_id=job,state=state); break
                if state!='PENDING': receipt.update(status='waiting for active stage',job_id=job); break
                previous=chain['previous_job_id'] if i==0 else chain['jobs'][MODES[i-1]]['job_id']
                before=accounting(previous)
                if before['State'] in ('PENDING','RUNNING','CONFIGURING','COMPLETING'):
                    receipt.update(status='waiting for predecessor',predecessor=previous); break
                if before['State']!='COMPLETED':
                    edit_cron(chain,False); receipt.update(status='stopped after predecessor failure',predecessor=previous); break
                earliest=earliest_start(before,chain['minimum_break_seconds'],chain.get('user_waived_four_hour_break',False))
                if datetime.now()<earliest:
                    receipt.update(status='GPU-free cooldown',predecessor=previous,not_before=earliest.isoformat()); break
                if active_project_jobs(): receipt['status']='waiting for another active project job'; break
                actual=validate_job(chain,mode,run(['scontrol','show','job','-o',job]))
                if actual.get('JobState')!='PENDING': raise ValueError('Candidate job state changed')
                if actual.get('Reason')!='JobHeldUser':
                    receipt.update(status='existing released job is queued',job_id=job); break
                dependency=actual.get('Dependency','').split('(')[0]
                if dependency not in ('afterok:'+previous,''):
                    raise ValueError('Candidate predecessor dependency changed')
                immediate=chain['minimum_break_seconds']==0 and chain.get('user_waived_four_hour_break',False)
                begin=datetime.now().replace(microsecond=0) if immediate else max(earliest,datetime.now()+timedelta(minutes=1)).replace(microsecond=0)
                run(['scontrol','update','JobId='+job,'StartTime='+('now' if immediate else begin.isoformat())])
                run(['scontrol','release',job])
                after=validate_job(chain,mode,run(['scontrol','show','job','-o',job]))
                if after.get('Reason')=='JobHeldUser': raise ValueError('Job release was not retained')
                receipt.update(status='released existing job',job_id=job,predecessor=previous,not_before=begin.isoformat()); break
            if receipt['status']=='complete': edit_cron(chain,False)
        atomic_json(root/'release_status.json',receipt)
        return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--chain',type=Path,required=True)
    parser.add_argument('--action',choices=('check-start','release-ready','install-scheduler'),required=True)
    parser.add_argument('--mode',choices=MODES); args=parser.parse_args()
    chain=json.loads(args.chain.read_text())
    if args.action=='check-start': check_start(chain,args.mode)
    elif args.action=='install-scheduler': print(json.dumps(edit_cron(chain,True)))
    else: print(json.dumps(release_ready(chain)))


if __name__=='__main__': main()
