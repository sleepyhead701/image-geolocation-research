"""Only enter the user's CPU evidence study on its own Slurm allocation."""
import argparse
import json
import os

from .fulltrain_dense_schedule import fields,run


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);args=p.parse_args()
    value=json.load(open(args.manifest));job=value['job_id']
    if os.environ.get('SLURM_JOB_ID')!=job:raise ValueError('Wrong Slurm allocation')
    text=run(['scontrol','show','job','-o',job]);f=fields(text)
    if f.get('Command')!=value['batch'] or f.get('WorkDir')!=value['source'] or f.get('Comment')!=value['comment']:
        raise ValueError('Study command/source identity changed')
    if 'gres/gpu' in f.get('ReqTRES',''):raise ValueError('No GPU should be allocated')
    for other in run(['squeue','-r','-h','-u','binhvp','-o','%i']).split():
        if other==job:continue
        text=run(['scontrol','show','job','-o',other]);g=fields(text)
        if any(s in text for s in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):
            if g.get('JobState') in ('RUNNING','COMPLETING','CONFIGURING','SUSPENDED'):
                raise ValueError('Another project allocation is active')


if __name__=='__main__':main()
