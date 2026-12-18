"""Queue classification adaptations as separate supervised benchmark baselines."""
from datetime import datetime
import json
import tarfile
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


def main():
    name='geobench_foundation_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    files=[p for folder in ('geobaseline','geofusion') for p in (ROOT/folder).rglob('*.py')
           if '__pycache__' not in p.parts]
    files += [p for p in (ROOT/'artifacts/streetclip_visual_split_20261110').glob('*') if p.is_file()]
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for rel in expected:t.add(ROOT/rel,arcname=rel,recursive=False)
    asset=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import json,tarfile,hashlib,subprocess
root=Path({REMOTE_ROOT!r}).resolve();source=root/'projects'/{name!r};out=root/'runs'/{name!r}
source.mkdir();out.mkdir()
with tarfile.open({asset['path']!r}) as t:
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in t.getmembers())
 t.extractall(source,filter='data')
for rel,sha in {expected!r}.items():
 with (source/rel).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
py=root/'envs/foundation_v3/bin/python';jobs=[]
for key in ('siglip2','dinov2','streetclip'):
 ids=[]
 for stage in ('download','evaluate'):
  gpu=stage=='evaluate'
  resources=('#SBATCH --gres=gpu:2g.35gb:1'+chr(10)+'#SBATCH --mem=48G'+chr(10)+'#SBATCH --time=2-23:00:00') if gpu else '#SBATCH --mem=8G'+chr(10)+'#SBATCH --time=04:00:00'
  command=f'{{py}} -m geofusion.geobench_foundation {{stage}} --encoder {{key}} --models-root {{root}}/models/foundation_v3'
  if gpu:command+=f' --prepared {{source}}/artifacts/streetclip_visual_split_20261110 --data-root {{root}}/data/compressed_dataset --output {{out}}/{{key}}'
  batch=source/f'{{key}}_{{stage}}.sbatch'
  batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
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
  if ids:cmd.append('--dependency=afterok:'+ids[0])
  cmd.append(str(batch));r=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
  if r.returncode:raise RuntimeError(r.stderr)
  ids.append(subprocess.check_output(cmd,text=True).strip().split(';')[0])
 jobs.append({{'model':key,'download_job':ids[0],'evaluate_job':ids[1],'output':str(out/key)}})
result={{'name':{name!r},'source':str(source),'output':str(out),'jobs':jobs}}
(root/'logs'/({name!r}+'.submission.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''',timeout=180)
    (ROOT/'artifacts/geobench_foundation_deployment.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
