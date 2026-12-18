"""No-break retry pair, explicitly authorized on 2026-12-13; still one allocation."""
import argparse
import json
import os
from pathlib import Path

from .durable_json import atomic_json
from .fulltrain_dense_schedule import run,fields,validate_job
from .candidate_schedule import schedule_lock


def check_start(pair,mode):
    if pair.get('minimum_break_seconds')!=0 or not pair.get('user_waived_four_hour_break'):
        raise ValueError('No-break execution requires this explicit user override')
    current=os.environ.get('SLURM_JOB_ID')
    if current!=pair['jobs'][mode]['job_id']:raise ValueError('Wrong allocation for the CLAHE retry')
    validate_job(pair,mode,run(['scontrol','show','job','-o',current]))
    for job in run(['squeue','-r','-h','-u','binhvp','-o','%i']).split():
        if job==current:continue
        text=run(['scontrol','show','job','-o',job]);f=fields(text)
        if any(p in text for p in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt']):
            if f.get('JobState') in ('RUNNING','CONFIGURING','COMPLETING','SUSPENDED'):
                raise ValueError('Another project allocation is active; do not overlap')
    if mode=='uniform_clahe':
        first=pair['jobs']['clahe']['job_id']
        text=run(['sacct','-X','-n','-P','-j',first,'-S','2026-12-01','--format=JobIDRaw,State'])
        matches=[r.split('|') for r in text.splitlines() if r.split('|')[0]==first]
        if len(matches)!=1 or matches[0][1]!='COMPLETED':raise ValueError('CLAHE training job did not complete')
        done=json.loads((Path(pair['output_root'])/'clahe/complete.json').read_text())
        if not done.get('all_three_seeds_complete') or not done.get('all_clahe_components_trained'):
            raise ValueError('Require completed trained CLAHE components before fusion')


def gate_candidates(pair,manifest_path):
    """Reschedule only the existing held candidate chain behind the retry pair."""
    manifest_path=Path(manifest_path);chain=json.loads(manifest_path.read_text())
    second=pair['jobs']['uniform_clahe']['job_id'];output=Path(chain['output_root'])
    with schedule_lock(output/'release_check.lock'):
        chain=json.loads(manifest_path.read_text())
        if chain['previous_job_id'] not in ('379557',second):
            raise ValueError('Candidate predecessor was changed by another action')
        observed={}
        for mode in ('adaptive','ranking','combined'):
            job=chain['jobs'][mode]['job_id']
            f=validate_job(chain,mode,run(['scontrol','show','job','-o',job]))
            if f.get('JobState')!='PENDING' or f.get('Reason')!='JobHeldUser':
                raise ValueError('Only reprioritize the three originally held candidate jobs')
            observed[mode]=f
        first=chain['jobs']['adaptive']['job_id']
        run(['scontrol','update','JobId='+first,'Dependency=afterok:'+second])
        after=validate_job(chain,'adaptive',run(['scontrol','show','job','-o',first]))
        if after.get('Dependency','').split('(')[0]!='afterok:'+second:
            raise ValueError('Candidate dependency update was not retained')
        backup=output/('schedule_before_'+Path(pair['source']).name+'.json')
        if not backup.exists():atomic_json(backup,chain)
        chain['previous_job_id']=second
        chain['clahe_retry_priority']={'pair_source':pair['source'],'retry_second_job':second,
            'authorization':pair['authorization'],'no_break_override_scope':'Only the two CLAHE retry jobs',
            'candidate_four_hour_break_unchanged':True}
        atomic_json(manifest_path,chain)
        receipt={'candidate_jobs':[chain['jobs'][m]['job_id'] for m in ('adaptive','ranking','combined')],
            'new_predecessor':second,'candidate_first_job':first,'candidate_chain_backup':str(backup),
            'candidate_algorithm_unchanged':True,'unrelated_jobs_modified':False}
        atomic_json(Path(pair['output_root'])/'candidate_schedule_gate.json',receipt)
        return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pair',type=Path,required=True)
    p.add_argument('--mode',choices=('clahe','uniform_clahe'),required=True);args=p.parse_args()
    check_start(json.loads(args.pair.read_text()),args.mode)


if __name__=='__main__':main()
