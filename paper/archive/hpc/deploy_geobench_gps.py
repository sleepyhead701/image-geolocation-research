"""Queue released GeoCLIP and PLONK with an explicit country-label adapter."""
from datetime import datetime
import json
import tarfile
import requests
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


def main():
    primary=ROOT/'analysis/geoguessr_report_20261120/primary_sources'
    name='geobench_gps_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    r=requests.get('https://huggingface.co/api/models/openai/clip-vit-large-patch14',timeout=60);r.raise_for_status()
    geometry=json.loads((primary/'naturalearth_metadata.json').read_text())
    specs=[]
    for key in ('geoclip','plonk'):
        repo=json.loads((primary/(key+'_repository.json')).read_text())
        weight=({'repo':'openai/clip-vit-large-patch14','revision':r.json()['sha']} if key=='geoclip'
                else {k:json.loads((primary/'plonk_metadata.json').read_text())[k] for k in ('repo','revision')})
        spec={'key':key,'official_repo':repo['repo'],'official_revision':repo['revision'],
              'weights':weight,'geometry_sha256':geometry['sha256'],
              'gps_samples':64 if key=='plonk' else None,'flow_steps':80 if key=='plonk' else None,
              'paper':'2309.16020' if key=='geoclip' else '2412.06781'}
        (stage/(key+'.json')).write_text(json.dumps(spec,indent=2));specs.append(spec)
    paths=[]
    for folder in ('geobaseline','geofusion'):
        paths += [p for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts]
    paths += [p for p in (ROOT/'artifacts/streetclip_visual_split_20261110').glob('*') if p.is_file()]
    paths += [ROOT/'hpc/setup_geobench_gps.py',ROOT/'tests/test_geobench.py']
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for relative in expected:t.add(ROOT/relative,arcname=relative,recursive=False)
        for spec in specs:t.add(stage/(spec['key']+'.json'),arcname='benchmark_specs/'+spec['key']+'.json')
        t.add(primary/'naturalearth_map_units.geojson',arcname='benchmark_specs/countries.geojson')
    asset=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
import tarfile,json,hashlib,subprocess
from pathlib import Path
root=Path({REMOTE_ROOT!r}).resolve();source=root/'projects'/{name!r};output=root/'runs'/{name!r}
source.mkdir();output.mkdir()
with tarfile.open({asset['path']!r}) as t:
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in t.getmembers())
 t.extractall(source,filter='data')
expected={expected!r}
for path,checksum in expected.items():
 with (source/path).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum,path
(source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
base=root/'envs/foundation_v3/bin/python';runtime=root/'envs/geobench_gps/bin/python'
jobs=[]
for spec in {specs!r}:
 key=spec['key'];official=root/'third_party'/('geobench_'+key+'_'+spec['official_revision'][:12])
 weights=root/'models/geobench'/(key+'_'+spec['weights']['revision'][:12])
 official.parent.mkdir(exist_ok=True)
 args=f'--spec {{source}}/benchmark_specs/{{key}}.json --official {{official}} --weights {{weights}}'
 ids=[]
 for stage in ('download','evaluate'):
  gpu=stage=='evaluate'
  resources=('#SBATCH --gres=gpu:2g.35gb:1'+chr(10)+'#SBATCH --mem=48G'+chr(10)+'#SBATCH --time=2-23:00:00') if gpu else '#SBATCH --mem=16G'+chr(10)+'#SBATCH --time=12:00:00'
  command=f'{{base}} {{source}}/hpc/setup_geobench_gps.py'+chr(10) if not gpu else ''
  command+=f'{{runtime}} -m geofusion.geobench_gps {{stage}} {{args}}'
  if gpu:command+=f' --prepared {{source}}/artifacts/streetclip_visual_split_20261110 --data-root {{root}}/data/compressed_dataset --geometry {{source}}/benchmark_specs/countries.geojson --streetclip {{root}}/models/foundation_v3/streetclip_e3561ba2ad9b --output {{output}}/{{key}}'
  batch=source/f'{{key}}_{{stage}}.sbatch'
  batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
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
  if ids:cmd.append('--dependency=afterok:'+ids[0])
  cmd.append(str(batch))
  probe=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
  if probe.returncode:raise RuntimeError(probe.stderr)
  ids.append(subprocess.check_output(cmd,text=True).strip().split(';')[0])
 jobs.append({{'model':key,'download_job':ids[0],'evaluate_job':ids[1],'output':str(output/key)}})
result={{'name':{name!r},'source':str(source),'output':str(output),'specs':{specs!r},'jobs':jobs}}
(root/'logs'/({name!r}+'.submission.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''',timeout=180)
    (ROOT/'artifacts/geobench_gps_deployment.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
