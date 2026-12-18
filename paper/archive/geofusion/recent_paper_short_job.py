"""One bounded allocation for PLONK and a conditional GAEA evaluation."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .paper_campaign import MANIFEST, completed, execute, save
from .short_paper_job import project_conflicts


def validate(config):
    root = Path(config['root']).resolve()
    expected = {'plonk_and_gaea': ['plonk', 'gaea'], 'plonk_short': ['plonk']}
    if config['pipeline'] not in expected or [t['key'] for t in config['tasks']] != expected[config['pipeline']]:
        raise ValueError('Only the two reviewed recent-paper pipelines are allowed')
    if config['manifest_sha256'] != MANIFEST or config['test_samples'] != 7504:
        raise ValueError('Require the fixed complete test')
    if config['walltime_hours'] != 20 or not 0 < config['execution_budget_seconds'] <= 18 * 3600:
        raise ValueError('Keep the entire job within 18 hours, with a 20-hour allocation ceiling')
    if config['automatic_requeue'] or config['automatic_next_job'] or config['dependency']:
        raise ValueError('No automatic requeue or job chaining')
    if config['minimum_break_hours'] < 4:
        raise ValueError('Keep a break between separately requested jobs')
    for key in ('source', 'output', 'prepared', 'data_root'):
        if not Path(config[key]).resolve().is_relative_to(root):
            raise ValueError('Path outside the allocated project directory')
    # A venv's python normally links to the system binary. Its environment
    # directory must stay in our allocation; the executable link may leave it.
    if not Path(config['python']).absolute().parent.resolve().is_relative_to(root):
        raise ValueError('Python environment outside the allocated project directory')
    return config


def forecast_seconds(sample_seconds, test_samples=7504):
    """Twice the 95th-percentile per-image time, plus 30 minutes overhead."""
    values = sorted(sample_seconds)
    if len(values) < 16 or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError('A fresh valid validation timing sample is required')
    p95 = values[math.ceil(.95 * len(values)) - 1]
    return p95 * test_samples * 2 + 1800


def recent_project_completions(text, root, own_id, now, break_hours=4):
    conflicts = []
    for line in text.splitlines():
        row = line.split('|')
        if len(row) < 5:
            continue
        job, name, end, state, workdir = row[:5]
        if job == own_id or end in ('Unknown', 'None', ''):
            continue
        if not (name.startswith('phuc_') and (workdir == root or workdir.startswith(root + '/'))):
            continue
        ended = datetime.fromisoformat(end)
        if ended <= now < ended + timedelta(hours=break_hours):
            conflicts.append({'job_id': job, 'ended_at': end, 'state': state})
    return conflicts


def run(c):
    validate(c)
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit() or os.environ.get('SLURM_JOB_NAME') != 'phuc_recent_papers':
        raise RuntimeError('Run only in the approved Slurm allocation')
    state = {'job_id': job, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
             'automatic_next_job': False, 'requeue': False, 'tasks': {}}
    path = out / 'recent_short_status.json'
    active = subprocess.check_output(['squeue', '-r', '-u', 'binhvp', '-h', '-t', 'R,CG,CF,S', '-o', '%i'], text=True)
    details = [subprocess.check_output(['scontrol', 'show', 'job', '-o', x], text=True)
               for x in active.split() if x != job]
    conflicts = project_conflicts(details, c['root'], job)
    now = datetime.now()
    history = subprocess.check_output(['sacct', '-X', '-u', 'binhvp', '-n', '-P', '-S',
        (now - timedelta(hours=4)).replace(microsecond=0).isoformat(),
        '--format=JobIDRaw,JobName%128,End,State,WorkDir%256'], text=True)
    cooling = recent_project_completions(history, c['root'], job, now, c['minimum_break_hours'])
    if conflicts or cooling:
        state.update(state='stopped_server_sharing_guard', active_conflicts=conflicts, cooling_jobs=cooling)
        save(path, state)
        print(json.dumps(state), flush=True)
        return
    preparation = json.loads((out / 'cpu_preparation.json').read_text())
    began = time.monotonic()
    for task in c['tasks']:
        key = task['key']
        entry = state['tasks'][key] = {}
        if preparation['tasks'].get(key, {}).get('state') != 'ready':
            entry.update(state='skipped_preparation_unavailable', preparation=preparation['tasks'].get(key))
            save(path, state)
            continue
        remaining = c['execution_budget_seconds'] - (time.monotonic() - began)
        if remaining < 2100:
            entry['state'] = 'skipped_insufficient_remaining_budget'
            save(path, state)
            continue
        entry['state'] = 'validation_timing'
        save(path, state)
        command = [c['python'], '-m', 'geofusion.recent_paper_probe', '--config', c['source'] + '/short_job.json', '--key', key]
        code = execute(command, c['source'], out / key / 'validation_probe.log', min(remaining, 1800))
        if code:
            entry.update(state='skipped_validation_probe_failed', returncode=code)
            save(path, state)
            continue
        timing = json.loads((out / key / 'validation_timing.json').read_text())
        predicted = timing['conservative_full_test_seconds']
        remaining = c['execution_budget_seconds'] - (time.monotonic() - began)
        if not math.isfinite(predicted) or predicted > remaining - 300:
            entry.update(state='skipped_runtime_exceeds_remaining_budget', timing=timing, remaining_seconds=remaining)
            save(path, state)
            continue
        entry.update(state='evaluating_full_test', conservative_full_test_seconds=predicted)
        save(path, state)
        code = execute(task['evaluate'], c['source'], out / key / 'evaluate.log', remaining - 120)
        if code:
            entry.update(state='failed_or_timed_out', returncode=code)
        elif completed({'output': task['output']}):
            entry.update(state='complete', metrics=task['output'] + '/metrics.json')
        else:
            entry['state'] = 'failed_missing_full_test_evidence'
        save(path, state)
    state.update(state='finished', finished_at_utc=datetime.now(timezone.utc).isoformat(),
                 elapsed_seconds=time.monotonic() - began,
                 completed_pipelines=[k for k, v in state['tasks'].items() if v['state'] == 'complete'])
    save(path, state)
    print(json.dumps(state), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    a = p.parse_args()
    run(json.loads(a.config.read_text()))


if __name__ == '__main__':
    main()
