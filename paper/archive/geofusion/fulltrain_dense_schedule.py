"""Schedule only the two explicitly requested jobs, with a GPU-free break."""
import argparse
from datetime import datetime,timedelta
import json
import os
from pathlib import Path
import re
import subprocess

from .durable_json import atomic_json


def run(command):
    return subprocess.run(command,capture_output=True,text=True,check=True,timeout=25).stdout.strip()


def fields(text):return dict(re.findall(r'(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)',text))


def second_begin(now,minimum_break_seconds):
    if minimum_break_seconds<4*3600:raise ValueError('Keep at least four hours free between jobs')
    # The first process exits immediately after releasing the second. The guard
    # exceeds the bounded scontrol calls and is checked again at job-2 startup.
    return (now+timedelta(seconds=minimum_break_seconds+300)).replace(microsecond=0)


def validate_job(pair,mode,description):
    job=fields(description);expected=pair['jobs'][mode]
    if (job.get('JobId')!=expected['job_id'] or job.get('Command')!=expected['batch']
            or job.get('WorkDir')!=pair['source'] or job.get('Comment')!=expected['comment']):
        raise ValueError('Refusing to change a job outside this exact requested pair')
    return job


def check_current(pair,mode):
    current=os.environ.get('SLURM_JOB_ID')
    if current!=pair['jobs'][mode]['job_id']:raise ValueError('Wrong Slurm allocation for pair stage')
    validate_job(pair,mode,run(['scontrol','show','job','-o',current]))
    root='/datastore/binhvp/DinhThienPhuc'
    for jid in run(['squeue','-r','-u','binhvp','-h','-o','%i']).split():
        if jid==current:continue
        text=run(['scontrol','show','job','-o',jid]);job=fields(text)
        owned=any(s in text for s in (root,'/datastore/binhvp/phucdt'))
        if owned and job.get('JobState') in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
            raise ValueError('Another project job is active; do not overlap GPU work')
    if mode=='xai_dense':
        first=pair['jobs']['uniform_dense']['job_id']
        text=run(['sacct','-X','-n','-P','-j',first,'-S','2026-12-01','--format=JobIDRaw,State,End'])
        rows=[r.split('|') for r in text.splitlines() if r.split('|')[0]==first]
        if len(rows)!=1 or rows[0][1]!='COMPLETED':raise ValueError('Uniform job must complete successfully first')
        ended=datetime.fromisoformat(rows[0][2])
        if (datetime.now()-ended).total_seconds()<pair['minimum_break_seconds']:
            raise ValueError('Required GPU-free break has not elapsed; exit without waiting on the GPU')


def release_second(pair):
    check_current(pair,'uniform_dense')
    completed=Path(pair['output_root'])/'uniform_dense/complete.json'
    value=json.loads(completed.read_text())
    if (value.get('mode')!='uniform_dense' or not value.get('all_three_seeds_complete')
            or not value.get('old_inputs_unchanged')):raise ValueError('Uniform scientific run did not complete')
    second=pair['jobs']['xai_dense']['job_id']
    job=validate_job(pair,'xai_dense',run(['scontrol','show','job','-o',second]))
    first=pair['jobs']['uniform_dense']['job_id']
    if job.get('JobState')!='PENDING' or job.get('Reason')!='JobHeldUser':
        raise ValueError('Second job is no longer the originally held pending stage')
    if job.get('Dependency','').split('(')[0]!='afterok:'+first:
        raise ValueError('Second job dependency changed')
    begin=second_begin(datetime.now(),pair['minimum_break_seconds'])
    run(['scontrol','update','JobId='+second,'StartTime='+begin.isoformat()])
    updated=validate_job(pair,'xai_dense',run(['scontrol','show','job','-o',second]))
    # Slurm exposes a held job's requested --begin as EligibleTime.
    timestamp=updated.get('EligibleTime')
    if timestamp not in (None,'Unknown') and datetime.fromisoformat(timestamp)<begin:
        raise ValueError('Slurm did not retain the required delayed eligibility')
    run(['scontrol','release',second])
    after=validate_job(pair,'xai_dense',run(['scontrol','show','job','-o',second]))
    if after.get('JobState')!='PENDING' or after.get('Reason')=='JobHeldUser':
        raise ValueError('Second job release was not confirmed')
    receipt={'first_job':first,'second_job':second,'released_at_server_local':datetime.now().isoformat(),
             'not_before_server_local':begin.isoformat(),'minimum_break_seconds':pair['minimum_break_seconds'],
             'dependency':'afterok:'+first,'new_jobs_submitted':0,'other_jobs_modified':False}
    atomic_json(Path(pair['output_root'])/'second_job_release.json',receipt)
    print(json.dumps(receipt),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair',type=Path,required=True);parser.add_argument('--mode',choices=('uniform_dense','xai_dense'))
    parser.add_argument('--action',choices=('check-start','release-second'),required=True);args=parser.parse_args()
    pair=json.loads(args.pair.read_text())
    if args.action=='release-second':release_second(pair)
    else:check_current(pair,args.mode)


if __name__=='__main__':main()
