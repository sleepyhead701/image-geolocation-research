"""Guard only the requested CLAHE pair, preserving a four-hour GPU-free break."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from .durable_json import atomic_json
from .fulltrain_dense_schedule import fields, run, second_begin, validate_job


def check_previous(job_id, minimum_break_seconds):
    text = run(['sacct', '-X', '-n', '-P', '-j', job_id, '-S', '2026-12-01', '--format=JobIDRaw,State,End'])
    rows = [r.split('|') for r in text.splitlines() if r.split('|')[0] == job_id]
    if len(rows) != 1 or rows[0][1] != 'COMPLETED':
        raise ValueError('The previous authorized job did not complete successfully')
    if (datetime.now()-datetime.fromisoformat(rows[0][2])).total_seconds() < minimum_break_seconds:
        raise ValueError('Four-hour GPU-free break has not elapsed; exit without GPU sleep')


def check_current(pair, mode):
    current = os.environ.get('SLURM_JOB_ID')
    if current != pair['jobs'][mode]['job_id']: raise ValueError('Wrong Slurm allocation')
    validate_job(pair, mode, run(['scontrol', 'show', 'job', '-o', current]))
    for jid in run(['squeue', '-r', '-u', 'binhvp', '-h', '-o', '%i']).split():
        if jid == current: continue
        text = run(['scontrol', 'show', 'job', '-o', jid]); job = fields(text)
        if any(p in text for p in ['/datastore/binhvp/DinhThienPhuc', '/datastore/binhvp/phucdt']):
            if job.get('JobState') in ('RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED'):
                raise ValueError('Another project job is active')
    previous = pair['jobs']['clahe']['job_id'] if mode == 'uniform_clahe' else pair['previous_job_id']
    check_previous(previous, pair['minimum_break_seconds'])


def release_second(pair):
    check_current(pair, 'clahe')
    value = json.loads((Path(pair['output_root'])/'clahe/complete.json').read_text())
    if value.get('mode') != 'clahe' or not value.get('all_three_seeds_complete') or not value.get('old_inputs_unchanged'):
        raise ValueError('The CLAHE scientific run did not complete')
    first = pair['jobs']['clahe']['job_id']; second = pair['jobs']['uniform_clahe']['job_id']
    job = validate_job(pair, 'uniform_clahe', run(['scontrol', 'show', 'job', '-o', second]))
    if job.get('JobState') != 'PENDING' or job.get('Reason') != 'JobHeldUser':
        raise ValueError('Second job is not the original held job')
    if job.get('Dependency', '').split('(')[0] != 'afterok:'+first:
        raise ValueError('Dependency changed')
    begin = second_begin(datetime.now(), pair['minimum_break_seconds'])
    run(['scontrol', 'update', 'JobId='+second, 'StartTime='+begin.isoformat()])
    changed = validate_job(pair, 'uniform_clahe', run(['scontrol', 'show', 'job', '-o', second]))
    eligible = changed.get('EligibleTime')
    if eligible not in (None, 'Unknown') and datetime.fromisoformat(eligible) < begin:
        raise ValueError('Slurm did not retain delayed eligibility')
    run(['scontrol', 'release', second])
    after = validate_job(pair, 'uniform_clahe', run(['scontrol', 'show', 'job', '-o', second]))
    if after.get('JobState') != 'PENDING' or after.get('Reason') == 'JobHeldUser':
        raise ValueError('Second job release was not confirmed')
    receipt = {'first_job': first, 'second_job': second, 'not_before_server_local': begin.isoformat(),
               'minimum_break_seconds': pair['minimum_break_seconds'], 'new_jobs_submitted': 0,
               'other_jobs_modified': False}
    atomic_json(Path(pair['output_root'])/'second_job_release.json', receipt)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--mode', choices=('clahe', 'uniform_clahe'))
    parser.add_argument('--action', choices=('check-start', 'release-second'), required=True)
    args = parser.parse_args(); pair = json.loads(args.pair.read_text())
    if args.action == 'release-second': release_second(pair)
    else: check_current(pair, args.mode)


if __name__ == '__main__': main()
