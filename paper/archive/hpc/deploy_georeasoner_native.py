"""Stage and, only with --stage submit, submit ONE GeoReasoner evaluation."""
from pathlib import Path
import argparse
import json

from deploy_gated_v2 import ROOT, REMOTE_ROOT, remote_python, upload

RECEIPT = ROOT/'artifacts/georeasoner_native_deployment.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('prepare', 'submit'), required=True)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepared = json.loads((ROOT/'artifacts/geopaper_native_preparation.json').read_text())
        archive = Path(prepared['archive'])
        remote_archive = REMOTE_ROOT+'/uploads/'+archive.name
        upload(archive, remote_archive)
        code = f'''
import json,hashlib,tarfile,subprocess,os,shlex
from pathlib import Path
root=Path({REMOTE_ROOT!r}).resolve(); source=Path({prepared['remote_source']!r});runs=Path({prepared['remote_runs']!r})
config=source/'configs'/{prepared.get('config_filename','geopaper_native_20261125.json')!r}
assert source.resolve().is_relative_to(root/'projects') and runs.resolve().is_relative_to(root/'runs')
archive=Path({remote_archive!r})
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()=={prepared['archive_sha256']!r}
source.mkdir(parents=True,exist_ok=False);runs.mkdir(parents=True,exist_ok=False)
with tarfile.open(archive) as t:
 for m in t.getmembers():
  assert m.isfile() and (source/m.name).resolve().is_relative_to(source.resolve())
 t.extractall(source,filter='data')
inventory=json.loads((source/'source_sha256.json').read_text())
for name,expected in inventory.items():
 assert hashlib.file_digest((source/name).open('rb'),'sha256').hexdigest()==expected,name
log=root/'logs'/('georeasoner_prepare_'+source.name+'.log')
command='source '+shlex.quote(str(source/'hpc/environment.sh'))+' && cd '+shlex.quote(str(source))+' && export GEO_RUNS='+shlex.quote(str(runs))+' && export GEO_NATIVE_CONFIG='+shlex.quote(str(config))+' && python3 hpc/setup_georeasoner_native_remote.py'
with log.open('ab') as out:
 process=subprocess.Popen(['bash','-lc',command],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
result={{'model':'georeasoner','source':str(source),'runs':str(runs),'config':str(config),'models_root':str(root/'models/geopaper_native'),
 'cpu_setup_pid':process.pid,'setup_log':str(log),'jobs_submitted':0,'gpu_allocations':0,
 'manifest_sha256':'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68',
 'test_samples':7504,'dataset':'GeoGuessr only; no OSV','tracks':['native','likelihood124']}}
(runs/'deployment.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
'''
        result = remote_python(code, timeout=90)
        RECEIPT.write_text(json.dumps(result, indent=2), encoding='utf8')
    else:
        prepared = json.loads(RECEIPT.read_text())
        runner = upload(ROOT/'hpc/run_georeasoner_native.sh', prepared['runs']+'/run_georeasoner_native.sh')
        code = f'''
import json,subprocess,os,shlex,hashlib
from pathlib import Path
root=Path({REMOTE_ROOT!r}).resolve();source=Path({prepared['source']!r});runs=Path({prepared['runs']!r})
config=Path({prepared.get('config',prepared['source']+'/configs/geopaper_native_20261125.json')!r})
assert source.resolve().is_relative_to(root/'projects') and runs.resolve().is_relative_to(root/'runs')
assert config.resolve().is_relative_to(source.resolve()/'configs')
ready=json.loads((runs/'preparation_status.json').read_text())
assert ready['stage']=='ready_for_one_gpu_job',ready
cpu_check=json.loads((runs/'cpu_runtime_import.json').read_text())
assert cpu_check['tokenizer_loaded'] and cpu_check['candidate_token_sequences_distinct']==124,cpu_check
assert cpu_check['release_adapter_probe_passed'],cpu_check
assert cpu_check['config_sha256']==hashlib.file_digest(config.open('rb'),'sha256').hexdigest()
if json.loads(config.read_text())['models']['georeasoner'].get('adapter_loading')=='paper_stacked_named':
 assert cpu_check['stacked_adapter_probe_passed'],cpu_check
if json.loads(config.read_text())['models']['georeasoner'].get('image_query_template')=='released_checkpoint':
 assert cpu_check['released_vocab_matches_base'] and cpu_check['image_query_template']=='released_checkpoint',cpu_check
runner=runs/'run_georeasoner_native.sh'
assert hashlib.file_digest(runner.open('rb'),'sha256').hexdigest()=={runner['sha256']!r}
subprocess.run(['bash','-n',str(runner)],check=True)
receipt=runs/'slurm_submission.json'
if receipt.exists():
 result=json.loads(receipt.read_text());result['submission_reused']=True
else:
 flag=runs/'submission_started.flag'
 fd=os.open(flag,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
 batch=runs/'georeasoner_native.sbatch'
 batch.write_text('#!/usr/bin/env bash\\nset -euo pipefail\\nexport GEO_SOURCE='+shlex.quote(str(source))+'\\nexport GEO_RUNS='+shlex.quote(str(runs))+'\\nexport GEO_NATIVE_CONFIG='+shlex.quote(str(config))+'\\nbash '+shlex.quote(str(runs/'run_georeasoner_native.sh'))+'\\n')
 cmd=['sbatch','--parsable','--account=uit','--partition=normal','--qos=mig2-35',
  '--gres=gpu:2g.35gb:1','--ntasks=1','--cpus-per-task=4','--mem=48G','--time=3-00:00:00','--requeue',
  '--job-name=phuc_geo_native','--chdir='+str(source),
  '--output='+str(root/'logs/georeasoner_native_%j.out'),'--error='+str(root/'logs/georeasoner_native_%j.err'),str(batch)]
 r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode:flag.unlink();raise RuntimeError(r.stderr)
 job=r.stdout.strip().split(';')[0];assert job.isdigit(),r.stdout
 result={{'model':'georeasoner','job_id':job,'jobs_submitted':1,'source':str(source),'runs':str(runs),'config':str(config),
  'test_samples':7504,'dataset':'GeoGuessr only; no OSV','tracks':['native','likelihood124'],
 'manifest_sha256':'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68',
 'runner_sha256':{runner['sha256']!r},'validation_preflights_before_test':True,
  'resources':{{'qos':'mig2-35','gpu':'2g.35gb:1','cpus':4,'ram':'48G','time_limit':'3 days'}},
  'stdout':str(root/'logs'/('georeasoner_native_'+job+'.out')),
  'stderr':str(root/'logs'/('georeasoner_native_'+job+'.err'))}}
 receipt.write_text(json.dumps(result,indent=2))
result['queue_snapshot']=subprocess.check_output(['squeue','-h','-j',result['job_id'],'-o','%i|%T|%M|%R'],text=True).strip()
print(json.dumps(result))
'''
        result = remote_python(code, timeout=45)
        RECEIPT.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
