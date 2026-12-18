"""Preflight and submit the remaining learned local-evidence/OSV experiments."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path

from hpc.prepare_fulltrain_dense_pair_remote import ROOT,project_queue,run,save,sha


def check_queue(allowed=()):
    jobs=project_queue()
    for job in jobs:
        if job['job_id'] in allowed:continue
        if job['job_id']=='308698' and job['fields'].get('Reason')=='JobHeldUser':continue
        raise ValueError('Inspect another project job before submitting')
    return jobs


def batch_text(source):
    py=ROOT/'envs/foundation_v3/bin/python'
    return '\n'.join(['#!/bin/bash','#SBATCH --account=uit','#SBATCH --partition=normal',
        '#SBATCH --qos=mig2-35','#SBATCH --gres=gpu:2g.35gb:1','#SBATCH --ntasks=1',
        '#SBATCH --cpus-per-task=8','#SBATCH --mem=48G','#SBATCH --time=20:00:00','#SBATCH --no-requeue',
        'set -eo pipefail',f'source {ROOT}/projects/geoguessr/hpc/environment.sh','set -u',f'cd {source}',
        f'export PYTHONPATH={source}:{ROOT}/envs/lt_soups_deps_20261201',
        'export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg',
        'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8',
        f'exec 9>{source}/allocation.lock','flock -n 9',
        f'{py} -u -m geofusion.learned_local_job_guard --manifest {source}/submission.json',
        f'timeout --signal=TERM --kill-after=60s 18h {py} -u -m geofusion.learned_local_study --config {source}/study.json'])+'\n'


def prepare(source):
    os.chdir(source)
    if (source/'prepared.json').exists():return json.loads((source/'prepared.json').read_text())
    config=json.loads((source/'deployment_request.json').read_text());queue=check_queue()
    out=Path(config['output_root'])
    if not out.resolve().is_relative_to(ROOT/'runs') or out.exists():raise ValueError('Use an isolated new output')
    out.mkdir(parents=True)
    probe=out/'capacity_probe.bin'
    try:
        with probe.open('wb') as f:
            for _ in range(256):f.write(b'P'*1024**2)
            f.flush();os.fsync(f.fileno())
    finally:probe.unlink(missing_ok=True)
    from geofusion.cache import canonical_hash
    snapshot={str(p.relative_to(source)):sha(p) for folder in ('geofusion','geobaseline','tests','research','hpc')
              for p in (source/folder).glob('*') if p.is_file()}
    config['source_snapshot_sha256']=canonical_hash(snapshot)
    save(source/'study.json',config)
    batch=source/'run_learned_local.sbatch';batch.write_text(batch_text(source))
    run(['bash','-n',str(batch)],timeout=20)
    for path in (source/'study.json',source/'frozen_baseline.json',batch):
        snapshot[str(path.relative_to(source))]=sha(path)
    save(source/'snapshot_sha256.json',snapshot)
    py=str(ROOT/'envs/foundation_v3/bin/python')
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT/'envs/lt_soups_deps_20261201'),
             CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
             OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    tests=run([py,'-m','pytest','-q','-p','no:cacheprovider','tests/test_learned_local_evidence.py',
               'tests/test_discriminative_local.py','tests/test_candidate_study.py'],cwd=source,env=env,timeout=240)
    (source/'cpu_tests.txt').write_text(tests)
    smoke=r'''
from pathlib import Path
import json,torch,numpy as np,time
from geofusion.local_evidence_data import GeoFrozenData,OsvFrozenData
from geofusion.learned_local_study import tensor_data
from geofusion.learned_local_evidence import PairwiseCropWeighter,covered_candidate_loss
c=json.loads(Path('study.json').read_text());torch.set_num_threads(4);result={}
for name,kind in [('geoguessr',GeoFrozenData),('osv',OsvFrozenData)]:
    start=time.monotonic();p=kind(c[name],Path(c['output_root'])/name)
    data=p.load(406,'val');_,head=p.heads(406)
    tiny={k:(v[:32] if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    tensors=tensor_data(tiny,'cpu');model=PairwiseCropWeighter('E9_full',head.linear.weight)
    logits=model(**{k:v for k,v in tensors.items() if k!='labels'})
    loss,covered=covered_candidate_loss(logits,tensors['candidates'],tensors['labels'],p.counts)
    loss.backward()
    assert torch.isfinite(loss) and covered>0
    assert model.weight_net[-1].weight.grad is not None
    result[name]={'protocol':p.protocol,'validation_images':len(data['y']),'crop_shape':list(data['crops'].shape),
                  'global_top10_shape':list(data['candidates'].shape),'tiny_loss':float(loss.detach()),
                  'tiny_covered':covered,'forward_backward_passed':True,'seconds':time.monotonic()-start,
                  'test_features_accessed':False,'old_inputs_verified':True}
    if name=='osv':
        encoder,processor=p.load_encoder(406,torch.device('cpu'))
        adapters=[v for name,v in encoder.named_parameters() if 'lora_' in name]
        assert adapters and any(torch.count_nonzero(v) for v in adapters) and not any(v.requires_grad for v in encoder.parameters())
        result['osv']['encoder_checkpoint_restored']=True
        del encoder,processor
print(json.dumps(result))
'''
    compile(smoke,'server_preflight','exec')
    proof=run([py,'-c',smoke],cwd=source,env=env,timeout=600)
    actual=json.loads(proof.strip().splitlines()[-1]);save(source/'verified_inputs.json',actual)
    receipt={'source':str(source),'output_root':str(out),'tests':tests.strip(),
             'source_snapshot_sha256':config['source_snapshot_sha256'],'preflight':actual,
             'queue_before':queue,'gpu_profile':'2g.35gb:1','maximum_concurrent_jobs':1,
             'walltime_hours':20,'internal_timeout_hours':18,'new_jobs':1,
             'prepared_at_server_local':datetime.now().astimezone().isoformat()}
    save(source/'prepared.json',receipt);return receipt


def submit(source):
    prepared=prepare(source);config=json.loads((source/'study.json').read_text());record=source/'submission.json'
    with (source/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if record.exists():return json.loads(record.read_text())
        check_queue()
        snapshot=json.loads((source/'snapshot_sha256.json').read_text())
        if any(sha(source/name)!=digest for name,digest in snapshot.items()):raise ValueError('Prepared source changed')
        batch=source/'run_learned_local.sbatch';comment=config['study_id']
        command=['sbatch','--parsable','--hold','--no-requeue','--nice=1000','--job-name=phuc_learned_local',
                 '--chdir='+str(source),'--comment='+comment,
                 '--output='+str(ROOT/'logs'/(config['study_id']+'_%j.out')),
                 '--error='+str(ROOT/'logs'/(config['study_id']+'_%j.err')),str(batch)]
        run([command[0],'--test-only',*command[1:]],timeout=45)
        job=run(command,timeout=45).strip().split(';')[0]
        if not job.isdigit():raise ValueError('No actual job ID')
        receipt={'study_id':config['study_id'],'job_id':job,'source':str(source),'batch':str(batch),
                 'output_root':config['output_root'],'comment':comment,'prepared':prepared,
                 'authorization':config['authorization'],'new_jobs_submitted':1,
                 'gpu_profile':'2g.35gb:1','no_requeue':True,
                 'submitted_at_server_local':datetime.now().astimezone().isoformat()}
        save(record,receipt);run(['scontrol','release',job],timeout=25)
        receipt.update(queue_after=check_queue([job]),released=True);save(record,receipt)
        return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');a=parser.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not source.is_relative_to(ROOT/'projects'):raise ValueError('Invalid source')
    print(json.dumps(submit(source) if a.submit else prepare(source)),flush=True)


if __name__=='__main__':main()
