"""Publish an immutable source snapshot and submit separate fresh seed jobs."""
from datetime import datetime
import json
from pathlib import Path
import tarfile
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


def main():
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    name='geobench_'+stamp
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    files=[]
    for folder in ('geobaseline','geofusion','configs'):
        files += [p for p in (ROOT/folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.yaml','.yml')]
    files += [ROOT/'tests/test_geobench.py']
    for p in (ROOT/'artifacts/streetclip_visual_split_20261110').glob('*'):
        if p.is_file():files.append(p)
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
    uploaded=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import json,tarfile,hashlib,subprocess
root=Path({REMOTE_ROOT!r}).resolve()
source=root/'projects'/{name!r};output=root/'runs'/{name!r}
source.mkdir();output.mkdir()
expected={expected!r}
with tarfile.open({uploaded['path']!r}) as t:
 assert {{m.name for m in t.getmembers()}}==set(expected)
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in t.getmembers())
 t.extractall(source,filter='data')
for name,sha in expected.items():
 with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
(source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
py=str(root/'envs/foundation_v3/bin/python')
subprocess.run([py,'-m','pytest','-q','tests/test_geobench.py'],cwd=source,check=True)
prepared=source/'artifacts/streetclip_visual_split_20261110'
cache=root/'runs/streetclip_extensions_20261112_141508/resolution672/features'
check="""from pathlib import Path
from geofusion.geobench_train import verify_split,verify_frozen_cache
from geobaseline.io import load_json
labels,rows,support,data=verify_split(Path({str(REMOTE_ROOT+'/projects/'+name+'/artifacts/streetclip_visual_split_20261110')!r}))
weights=load_json('/datastore/binhvp/DinhThienPhuc/models/foundation_v3/streetclip_e3561ba2ad9b/verified_weights.json')
verify_frozen_cache(Path('/datastore/binhvp/DinhThienPhuc/runs/streetclip_extensions_20261112_141508/resolution672/features'),rows,weights)
print('Full manifest and official frozen cache verified')
"""
subprocess.run([py,'-c',check],cwd=source,check=True)
jobs=[]
for seed in (406,407,408):
 batch=source/f'train_{{seed}}.sbatch'
 text=f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-23:00:00
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
cd {{source}}
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
{{py}} -m geofusion.geobench_train --root {{root}} --prepared {{prepared}} --models-root {{root}}/models/foundation_v3 --frozen-cache {{cache}} --output {{output}}/ours/seed_{{seed}} --seed {{seed}}
"""
 batch.write_text(text)
 subprocess.run(['bash','-n',str(batch)],check=True)
 cmd=['sbatch','--parsable',f'--job-name=geo_best_{{seed}}',f'--output={{root}}/logs/{name}_{{seed}}_%j.out',f'--error={{root}}/logs/{name}_{{seed}}_%j.err',str(batch)]
 subprocess.run(cmd[:1]+['--test-only']+cmd[1:],check=True,capture_output=True)
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
 assert job.isdigit()
 jobs.append({{'seed':seed,'job_id':job,'output':str(output/f'ours/seed_{{seed}}')}})
result={{'name':{name!r},'source':str(source),'output':str(output),'jobs':jobs,'manifest_sha256':'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68','new_training':True}}
(root/'logs'/({name!r}+'.submission.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''',timeout=180)
    (ROOT/'artifacts/geobench_deployment.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
