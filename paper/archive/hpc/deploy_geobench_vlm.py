"""Independent, resumable same-split benchmarks using native HF model classes."""
from datetime import datetime
import argparse
import json
from pathlib import Path
import tarfile
import requests
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--family',choices=('native','internvl','gaea'),default='native')
    args=parser.parse_args()
    primary=ROOT/'analysis/geoguessr_report_20261120/primary_sources'
    name='geobench_vlm_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    models=[]
    keys=(('internvl1','internvl4','internvl8') if args.family=='internvl' else
          ('gaea',) if args.family=='gaea' else
          ('qwen2','qwen4','qwen8','llava_mistral','llava_vicuna','globe'))
    for key in keys:
        meta=json.loads((primary/f'{key}_metadata.json').read_text())
        if key=='gaea':meta={'repo':meta['id'],'revision':meta['sha'],'gated':meta.get('gated')}
        assert not meta['gated']
        spec={'key':key,'repo':meta['repo'],'revision':meta['revision'],
              'max_new_tokens':128,
              'paper':'2506.14674' if key=='globe' else '2604.16248'}
        if args.family=='internvl':
            review=json.loads((primary/f'{key}_source_review.json').read_text())
            spec.update(backend='internvl',reviewed_source_sha256=review['sha256'])
        if key=='gaea':
            base='Qwen/Qwen2.5-VL-7B-Instruct'
            r=requests.get('https://huggingface.co/api/models/'+base,timeout=60);r.raise_for_status()
            spec.update(backend='peft',base_model={'repo':base,'revision':r.json()['sha']},paper='2503.16423')
        path=stage/(key+'.json');path.write_text(json.dumps(spec,indent=2))
        models.append(spec)
    if args.family=='native':
        repo='llava-hf/llama3-llava-next-8b-hf'
        r=requests.get('https://huggingface.co/api/models/'+repo,timeout=60);r.raise_for_status()
        spec={'key':'llava_llama3','repo':repo,'revision':r.json()['sha'],
              'max_new_tokens':128,'paper':'2604.16248'}
        (stage/'llava_llama3.json').write_text(json.dumps(spec,indent=2));models.append(spec)
        (primary/'llava_llama3_metadata.json').write_text(json.dumps(r.json(),indent=2))
    paths=[]
    for folder in ('geobaseline','geofusion'):
        paths += [p for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts]
    paths += list((ROOT/'artifacts/streetclip_visual_split_20261110').glob('*'))
    paths += [ROOT/'tests/test_geobench.py',ROOT/'hpc/setup_geobench_peft.py']
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in paths if p.is_file()}
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for relative in expected:t.add(ROOT/relative,arcname=relative,recursive=False)
        for spec in models:t.add(stage/(spec['key']+'.json'),arcname='benchmark_specs/'+spec['key']+'.json')
    asset=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
import json,hashlib,tarfile,subprocess
from pathlib import Path
root=Path({REMOTE_ROOT!r}).resolve();source=root/'projects'/{name!r};out=root/'runs'/{name!r}
source.mkdir();out.mkdir()
with tarfile.open({asset['path']!r}) as t:
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in t.getmembers())
 t.extractall(source,filter='data')
expected={expected!r}
for path,checksum in expected.items():
 with (source/path).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum,path
(source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
py=root/'envs/foundation_v3/bin/python'
subprocess.run([str(py),'-m','pytest','-q','tests/test_geobench.py'],cwd=source,check=True)
models={models!r};jobs=[]
legacy_setup=None
if {args.family=='gaea'!r}:
 batch=source/'peft_setup.sbatch'
 batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
{{py}} {{source}}/hpc/setup_geobench_peft.py
""")
 legacy_setup=subprocess.check_output(['sbatch','--parsable','--job-name=geo_peft_env',f'--output={{root}}/logs/{name}_setup_%j.out',str(batch)],text=True).strip().split(';')[0]
if {args.family=='internvl'!r}:
 setup=source/'legacy_setup.py'
 setup.write_text("""import json,subprocess,sys,sysconfig
from pathlib import Path
root=Path('/datastore/binhvp/DinhThienPhuc')
base=root/'envs/foundation_v3/bin/python'
env=root/'envs/geobench_internvl245'
if not (env/'bin/python').exists():subprocess.run([str(base),'-m','venv',str(env)],check=True)
py=env/'bin/python'
paths=json.loads(subprocess.check_output([str(base),'-c','import sys,json;print(json.dumps([p for p in sys.path if p.endswith(\"site-packages\")]))'],text=True))
site=Path(subprocess.check_output([str(py),'-c','import sysconfig;print(sysconfig.get_paths()[\"purelib\"])'],text=True).strip())
(site/'z_foundation_packages.pth').write_text(chr(10).join(paths)+chr(10))
subprocess.run([str(py),'-m','pip','install','--no-deps','transformers==4.45.2','tokenizers==0.20.3','timm==0.9.16','einops==0.8.1','sentencepiece==0.2.1','accelerate==1.11.0','psutil==7.1.0'],check=True)
subprocess.run([str(py),'-c','import torch,transformers,tokenizers,timm;print(torch.__version__,transformers.__version__)'],check=True)
""")
 batch=source/'legacy_setup.sbatch'
 batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
{{py}} {{setup}}
""")
 legacy_setup=subprocess.check_output(['sbatch','--parsable','--job-name=geo_legacy_env',f'--output={{root}}/logs/{name}_setup_%j.out',str(batch)],text=True).strip().split(';')[0]
def submit(key,stage,dependency=None):
 spec=source/'benchmark_specs'/(key+'.json')
 modeldir=root/'models/geobench'/(key+'_'+json.loads(spec.read_text())['revision'][:12])
 if key=='qwen4':modeldir=root/'models/qwen3_vl_4b_ebb281ec70b0'
 batch=source/f'{{key}}_{{stage}}.sbatch'
 resources=('#SBATCH --qos=mig2-35\\n#SBATCH --gres=gpu:2g.35gb:1\\n#SBATCH --mem=48G\\n#SBATCH --time=2-23:00:00'
            if stage=='evaluate' else '#SBATCH --qos=mig2-35\\n#SBATCH --mem=16G\\n#SBATCH --time=12:00:00')
 runtime=root/'envs/geobench_internvl245/bin/python' if stage=='evaluate' and {args.family=='internvl'!r} else py
 if stage=='evaluate' and {args.family=='gaea'!r}:runtime=root/'envs/geobench_peft/bin/python'
 base=f'{{runtime}} -m geofusion.geobench_vlm {{stage}} --spec {{spec}} --model-dir {{modeldir}}'
 command=base
 if stage=='evaluate':
  extra=f' --prepared {{source}}/artifacts/streetclip_visual_split_20261110 --data-root {{root}}/data/compressed_dataset'
  command=base+extra+f' --output {{out}}/{{key}}_preflight --preflight-only\\n'+base+extra+f' --output {{out}}/{{key}}'
 batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
{{resources}}
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
cd {{source}}
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
{{command}}
""")
 subprocess.run(['bash','-n',str(batch)],check=True)
 cmd=['sbatch','--parsable','--job-name=geo_'+key+'_'+stage[:3],f'--output={{root}}/logs/{name}_{{key}}_{{stage}}_%j.out',f'--error={{root}}/logs/{name}_{{key}}_{{stage}}_%j.err']
 if dependency:cmd.append('--dependency=afterok:'+dependency)
 cmd.append(str(batch))
 probe=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
 if probe.returncode:raise RuntimeError(probe.stderr)
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0];assert job.isdigit()
 return job
for spec in models:
 key=spec['key'];download=submit(key,'download')
 dependency=download+(':'+legacy_setup if legacy_setup else '')
 evaluate=submit(key,'evaluate',dependency)
 jobs.append({{'model':key,'download_job':download,'evaluate_job':evaluate,'output':str(out/key)}})
result={{'name':{name!r},'source':str(source),'output':str(out),'models':models,'jobs':jobs,'legacy_setup_job':legacy_setup}}
(root/'logs'/({name!r}+'.submission.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''',timeout=180)
    receipt=('geobench_internvl_deployment.json' if args.family=='internvl' else
             'geobench_gaea_deployment.json' if args.family=='gaea' else 'geobench_vlm_deployment.json')
    (ROOT/'artifacts'/receipt).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
