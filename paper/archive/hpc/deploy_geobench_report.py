"""Queue a gated report after all selected training and benchmark jobs succeed."""
from datetime import datetime
import json
from pathlib import Path
import tarfile
from deploy_gated_v2 import ROOT,REMOTE_ROOT,remote_python,upload,digest


def main():
    analysis=ROOT/'analysis/geoguessr_report_20261120'
    receipt_names=['geobench_deployment.json','geobench_vlm_deployment.json',
        'geobench_internvl_deployment.json','geobench_gaea_deployment.json',
        'geobench_gps_deployment.json','geobench_foundation_deployment.json']
    receipts=[json.loads((ROOT/'artifacts'/n).read_text()) for n in receipt_names]
    ours=receipts[0]
    entries=[{'key':'ours','kind':'ours','output':ours['output']+'/ours','source':ours['source']}]
    dependencies=[j['job_id'] for j in ours['jobs']]
    jobs=[{'model':'ours_seed_'+str(j['seed']),'job_id':j['job_id'],'stage':'train_test'} for j in ours['jobs']]
    for receipt in receipts[1:]:
        for j in receipt['jobs']:
            kind=('gps_adapter' if j['model'] in ('geoclip','plonk') else
                  'foundation_supervised' if j['model'] in ('siglip2','dinov2') else 'zero_shot')
            entries.append({'key':j['model'],'kind':kind,'output':j['output'],'source':receipt['source']})
            dependencies.append(j['evaluate_job'])
            jobs.extend([{'model':j['model'],'job_id':j['download_job'],'stage':'download'},
                         {'model':j['model'],'job_id':j['evaluate_job'],'stage':'evaluate'}])
        if receipt.get('legacy_setup_job'):
            jobs.append({'model':receipt['name'],'job_id':receipt['legacy_setup_job'],'stage':'environment'})
    assert len(entries)==17 and len(dependencies)==19
    name='geobench_report_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    campaign={'authorized_root':REMOTE_ROOT,'entries':entries,'evaluation_jobs':dependencies,
        'jobs':jobs,'source_snapshots':sorted({r['source'] for r in receipts}),
        'research_cutoff':'2026-11-21','main_method_choice':'User explicitly selected historical 64.32% Macro-F1 version',
        'source_workbook':{'path':json.loads((analysis/'workbook_extracted.json').read_text(encoding='utf8'))['source'],
            'sha256':json.loads((analysis/'workbook_extracted.json').read_text(encoding='utf8'))['sha256']},
        'logger_note':'osv_lora_* stage names in the shared training helper are legacy names; these new jobs use GeoGuessr manifest ec4502 and data/compressed_dataset only',
        'report_directory':REMOTE_ROOT+'/runs/'+name}
    stage=ROOT/'tmp'/name;stage.mkdir(parents=True)
    (stage/'campaign.json').write_text(json.dumps(campaign,indent=2,ensure_ascii=False),encoding='utf8')
    files=[p for folder in ('geobaseline','geofusion') for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts]
    files += [ROOT/'tests/test_geobench.py',ROOT/'tests/test_geobench_report.py',ROOT/'tests/test_geobench_journal.py',
              ROOT/'tests/test_geobench_audit.py']
    files += [p for p in (ROOT/'artifacts/streetclip_visual_split_20261110').glob('*') if p.is_file()]
    files += [analysis/'literature_catalog_current.json',analysis/'review_notes.json']
    expected={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    archive=stage/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for rel in expected:t.add(ROOT/rel,arcname=rel,recursive=False)
        t.add(stage/'campaign.json',arcname='campaign.json',recursive=False)
    asset=upload(archive,f'{REMOTE_ROOT}/tmp/{name}.tar.gz')
    result=remote_python(f'''
from pathlib import Path
import json,tarfile,hashlib,subprocess
root=Path({REMOTE_ROOT!r}).resolve();source=root/'projects'/{name!r};out=root/'runs'/{name!r}
source.mkdir();out.mkdir()
with tarfile.open({asset['path']!r}) as t:
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in t.getmembers())
 t.extractall(source,filter='data')
for rel,checksum in {expected!r}.items():
 with (source/rel).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==checksum,rel
(source/'snapshot_sha256.json').write_text(json.dumps({expected!r},indent=2))
py=root/'envs/foundation_v3/bin/python'
subprocess.run([str(py),'-m','pytest','-q','tests/test_geobench.py','tests/test_geobench_report.py','tests/test_geobench_journal.py','tests/test_geobench_audit.py'],cwd=source,check=True)
batch=source/'report.sbatch'
batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
cd {{source}}
export OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
{{py}} -m geofusion.geobench_report --campaign {{source}}/campaign.json --catalog {{source}}/analysis/geoguessr_report_20261120/literature_catalog_current.json --notes {{source}}/analysis/geoguessr_report_20261120/review_notes.json --support {{source}}/artifacts/streetclip_visual_split_20261110/class_support.csv --output {{out}}
""")
subprocess.run(['bash','-n',str(batch)],check=True)
cmd=['sbatch','--parsable','--job-name=geo_final_report','--dependency=afterok:'+':'.join({dependencies!r}),
    '--kill-on-invalid-dep=yes',f'--output={{root}}/logs/{name}_%j.out',f'--error={{root}}/logs/{name}_%j.err',str(batch)]
r=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
if r.returncode:raise RuntimeError(r.stderr)
job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
result={{'job_id':job,'source':str(source),'output':str(out),
 'report':str(out/'Bao_cao_GeoGuessr_benchmark.html'),'dependencies':{dependencies!r},
 'baseline_configurations':16,'main_configuration':1,'seed_runs_main':3,
 'report_policy':'Only publish when all 19 GPU jobs succeeded and all 17 model results pass coverage, split and per-class checks'}}
(root/'logs'/({name!r}+'.submission.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''',timeout=180)
    (ROOT/'artifacts/geobench_report_deployment.json').write_text(json.dumps(result,indent=2))
    (analysis/'campaign.json').write_text(json.dumps(campaign,ensure_ascii=False,indent=2),encoding='utf8')
    (analysis/'progress.json').write_text(json.dumps({'stage':'submitted','receipts':receipt_names,
        'report_job':result,'all_results_complete':False,
        'remaining':'GPU evaluations, automatic report collection, download and final Word render/visual QA'},indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
