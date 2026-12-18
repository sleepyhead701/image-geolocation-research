"""Check allocation identity and exclude overlapping allocations for this project."""
import argparse
import json
import os
import re
import subprocess


def fields(text):
    return dict(re.findall(r'(\S+?)=(\S+)',text))


def command(args):
    return subprocess.check_output(args,text=True,timeout=30)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args()
    value=json.load(open(a.manifest));job=value['job_id']
    if os.environ.get('SLURM_JOB_ID')!=job:raise ValueError('Wrong allocation')
    own=fields(command(['scontrol','show','job','-o',job]))
    if any(own.get(k)!=value[v] for k,v in [('Command','batch'),('WorkDir','source'),('Comment','comment')]):
        raise ValueError('Source/command identity changed')
    tres=own.get('ReqTRES','')
    if not ('gres/gpu=1' in tres or 'gres/gpu:2g.35gb=1' in tres):
        raise ValueError('Expected one MIG GPU')
    for other in command(['squeue','-r','-h','-u','binhvp','-o','%i']).split():
        if other==job:continue
        text=command(['scontrol','show','job','-o',other]);row=fields(text)
        if any(p in text for p in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):
            if row.get('JobState') in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
                raise ValueError('Another project allocation is active')


if __name__=='__main__':main()
