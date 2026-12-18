"""CPU preflight and idempotent submission of exactly three requested studies."""
import argparse
from datetime import datetime,timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess

from hpc.prepare_fulltrain_dense_pair_remote import ROOT,project_queue,run,save,sha

MODES=('adaptive','ranking','combined')
EXISTING={'308698','379555','379557'}


def queue(allowed=()):
    jobs=project_queue()
    if any(j['job_id'] not in EXISTING|set(allowed) for j in jobs):
        raise ValueError('Unexpected own project job appeared')
    return jobs


def batch_text(source,mode):
    py=ROOT/'envs/foundation_v3/bin/python'
    lines=['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal','#SBATCH --qos=mig2-35',
        '#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --mem=16G',
        '#SBATCH --time=20:00:00','#SBATCH --no-requeue']
    if mode!='combined':lines.append('#SBATCH --gres=gpu:2g.35gb:1')
    lines.extend(['set -eo pipefail',f'source {ROOT}/projects/geoguessr/hpc/environment.sh','set -u',
        f'cd {source}',f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
        'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
        'export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2'])
    if mode=='combined':lines.append('export CUDA_VISIBLE_DEVICES=""')
    lines.extend([f'exec 9>{source}/study_allocation.lock','flock -n 9',
        f'{py} -u -m geofusion.candidate_schedule --chain {source}/chain_manifest.json --mode {mode} --action check-start',
        f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.candidate_study --config {source}/study.json --mode {mode}'])
    return '\n'.join(lines)+'\n'


def prepare(source):
    os.chdir(source)
    if (source/'prepared.json').exists():return json.loads((source/'prepared.json').read_text())
    config=json.loads((source/'deployment_request.json').read_text()); own=queue()
    output=Path(config['output_root'])
    if not output.resolve().is_relative_to(ROOT/'runs') or output.exists():raise ValueError('Use a new output')
    output.mkdir(parents=True)
    probe=output/'capacity_probe.bin';size=128*1024**2;block=b'R'*1024**2
    try:
        with probe.open('wb') as stream:
            for _ in range(size//len(block)):stream.write(block)
            stream.flush();os.fsync(stream.fileno())
        if probe.stat().st_size!=size:raise OSError('Persistent quota probe incomplete')
    finally:probe.unlink(missing_ok=True)
    from geofusion.cache import canonical_hash
    snapshot={str(p.relative_to(source)):sha(p) for folder in ['geofusion','geobaseline'] for p in (source/folder).glob('*.py')}
    config['source_snapshot_sha256']=canonical_hash(snapshot);save(source/'study.json',config)
    for mode in MODES:
        p=source/f'run_{mode}.sbatch';p.write_text(batch_text(source,mode));run(['bash','-n',str(p)],timeout=20)
    wrapper=source/'release_ready.sh'
    wrapper.write_text('#!/bin/bash\nset -eo pipefail\n'+f'source {ROOT}/projects/geoguessr/hpc/environment.sh\nset -u\ncd {source}\n'+
        f'export PYTHONPATH={source} PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""\n'+
        f'exec {ROOT}/envs/foundation_v3/bin/python -u -m geofusion.candidate_schedule --chain {source}/chain_manifest.json --action release-ready >> {output}/release_checks.log 2>&1\n')
    wrapper.chmod(0o755);run(['bash','-n',str(wrapper)],timeout=20)
    for p in [source/'study.json',source/'hpc/prepare_candidate_study_remote.py',source/'hpc/prepare_fulltrain_dense_pair_remote.py',wrapper,*[source/f'run_{m}.sbatch' for m in MODES]]:
        snapshot[str(p.relative_to(source))]=sha(p)
    save(source/'snapshot_sha256.json',snapshot)
    py=str(ROOT/'envs/foundation_v3/bin/python')
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),
        CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_candidate_study.py','tests/test_fulltrain_clahe.py',
        'tests/test_fulltrain_dense.py','tests/test_fulltrain_dense_schedule.py','tests/test_streetclip_clahe_recovery.py',
        'tests/test_streetclip_crop_experiments.py'],cwd=source,env=env,timeout=240)
    (source/'cpu_tests.txt').write_text(tests)
    verified=run([py,'-m','geofusion.candidate_study','--config',str(source/'study.json'),'--mode','adaptive','--verify-only'],
                 cwd=source,env=env,timeout=240)
    (source/'verified_inputs.json').write_text(verified)
    cron=subprocess.run(['systemctl','is-active','cron'],capture_output=True,text=True,timeout=20)
    if cron.returncode or cron.stdout.strip()!='active':raise ValueError('Non-GPU release scheduler is not active')
    # Cron has a minimal PATH and no initialized Slurm modules. Verify that exact case.
    cron_env={k:os.environ[k] for k in ['HOME','USER','LOGNAME'] if k in os.environ}
    cron_env.update(PATH='/usr/bin:/bin',SHELL='/bin/bash')
    probe_code=f'''set -eo pipefail
source {ROOT}/projects/geoguessr/hpc/environment.sh
cd {source}
export PYTHONPATH={source} PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
command -v sacct scontrol squeue
{py} -c "import sys;import geofusion.candidate_schedule;assert 'torch' not in sys.modules;print('stdlib-only scheduler imports passed')"
'''
    cron_probe=run(['/usr/bin/bash','--noprofile','--norc','-c',probe_code],env=cron_env,cwd=source,timeout=60)
    receipt={'source':str(source),'output_root':str(output),'cpu_tests':tests.strip(),'verified_inputs':True,
        'capacity_write_fsync_bytes':size,'source_snapshot_sha256':config['source_snapshot_sha256'],
        'queue_before':own,'seeds':[406,407,408],'modes':list(MODES),'encoder_retraining':False,
        'head_training':'Ranking only: matched warm-start LA-CE, listwise, pairwise; 60 epochs per arm/seed',
        'baseline_macro_f1_mean':.6571529705982385,'ranking_alpha':config['ranking_alpha'],
        'gpu_per_job':{'adaptive':'MIG 2g.35gb x1','ranking':'MIG 2g.35gb x1','combined':'CPU only, no GPU'},
        'walltime_hours_each':20,'execution_budget_hours_each':18,'minimum_break_hours':4,
        'runtime_estimate_hours':{'adaptive':[.3,1.5],'ranking':[2,6],'combined':[.1,.5]},
        'runtime_evidence':'Frozen 3-seed uniform extraction+one head took 1h17m in job 369705. Adaptive extracts val/test only; ranking extracts one dense readout then fits three small head pairs; combined only reads saved score tables.',
        'scheduler':'Short cron check every five minutes, only releases these three existing jobs after actual predecessor EndTime+4h05m; no GPU and no sbatch calls. Removes its own entry on completion/failure/expiry.',
        'minimal_cron_environment_probe':cron_probe.strip(),
        'prepared_at_server_local':datetime.now().isoformat()}
    save(source/'prepared.json',receipt);return receipt


def submit(source):
    prepared=prepare(source);config=json.loads((source/'study.json').read_text());record=source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():return json.loads(record.read_text())
        manifest=source/'chain_manifest.json'
        chain=json.loads(manifest.read_text()) if manifest.exists() else {
            'source':str(source),'output_root':config['output_root'],'minimum_break_seconds':14400,
            'previous_job_id':'379557','authorization':config['authorization'],'jobs':{},
            'cron_tag':'phuc_'+config['study_id'],'expires_at_server_local':(datetime.now()+timedelta(days=15)).isoformat(),
            'automatic_additional_jobs':False}
        queue([j['job_id'] for j in chain['jobs'].values()])
        snapshot=json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/p)!=wanted for p,wanted in snapshot.items()):raise ValueError('Prepared source changed')
        for i,mode in enumerate(MODES):
            if mode in chain['jobs']:continue
            previous=chain['previous_job_id'] if i==0 else chain['jobs'][MODES[i-1]]['job_id']
            batch=source/f'run_{mode}.sbatch';comment=config['study_id']+'_'+mode
            command=['sbatch','--parsable','--hold','--no-requeue','--nice=1000','--job-name=phuc_cand_'+mode,
                '--chdir='+str(source),'--comment='+comment,'--dependency=afterok:'+previous,
                '--output='+str(ROOT/'logs'/(config['study_id']+'_'+mode+'_%j.out')),
                '--error='+str(ROOT/'logs'/(config['study_id']+'_'+mode+'_%j.err')),str(batch)]
            run([command[0],'--test-only',*command[1:]],timeout=45)
            job=run(command,timeout=45).strip().split(';')[0]
            if not job.isdigit():raise ValueError('No numeric Slurm job ID returned')
            chain['jobs'][mode]={'job_id':job,'batch':str(batch),'comment':comment};save(manifest,chain)
        from geofusion.candidate_schedule import edit_cron,release_ready
        registration=edit_cron(chain,True);initial=release_ready(chain)
        jobs=queue([j['job_id'] for j in chain['jobs'].values()])
        expected={j['job_id'] for j in chain['jobs'].values()}
        if not expected.issubset({j['job_id'] for j in jobs}):raise ValueError('Not all three jobs observed')
        receipt={'study_id':config['study_id'],**chain,'prepared':prepared,'scheduler_registration':registration,
            'initial_release_check':initial,'queue_after':jobs,'submitted_at_server_local':datetime.now().isoformat(),
            'old_clahe_jobs_unchanged':True,'old_random_job_308698_untouched':True,'requeue':False}
        save(record,receipt);return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submit',action='store_true');args=p.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not source.resolve().is_relative_to(ROOT/'projects'):raise ValueError('Wrong deployment root')
    print(json.dumps(submit(source) if args.submit else prepare(source)),flush=True)


if __name__=='__main__':main()
