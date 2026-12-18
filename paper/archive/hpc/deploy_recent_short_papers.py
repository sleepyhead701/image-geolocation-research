"""Prepare and queue the feasible PLONK paper pipeline in one bounded job."""
from datetime import datetime
import json
from pathlib import Path
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    receipt_path = ROOT / 'artifacts/recent_papers_short_20261207_deployment.json'
    if receipt_path.exists():
        print(receipt_path.read_text(encoding='utf-8'))
        return
    preparation_path = ROOT / 'artifacts/recent_papers_short_20261207_preparation.json'
    if preparation_path.exists():
        blocked = json.loads(preparation_path.read_text(encoding='utf-8'))
        if blocked.get('status') == 'not_submitted_disk_quota':
            print(json.dumps(blocked, indent=2))
            return
    record = REMOTE_ROOT + '/logs/recent_papers_short_20261207.submission.json'
    prior = remote_python(f"import json;from pathlib import Path;p=Path({record!r});print(json.dumps(json.loads(p.read_text()) if p.exists() else {{}}))")
    if prior:
        receipt_path.write_text(json.dumps(prior, indent=2), encoding='utf-8')
        print(json.dumps(prior, indent=2))
        return
    name = 'recent_papers_short_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    source, output = (REMOTE_ROOT + '/' + x + '/' + name for x in ('projects', 'runs'))
    py = REMOTE_ROOT + '/envs/papers_20261207_modern/bin/python'
    prepared = source + '/artifacts/streetclip_visual_split_20261110'
    data = REMOTE_ROOT + '/data/compressed_dataset'
    c = {'name': name, 'root': REMOTE_ROOT, 'source': source, 'output': output,
         'python': py, 'prepared': prepared, 'data_root': data, 'pipeline': 'plonk_short',
         'manifest_sha256': 'ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68',
         'test_samples': 7504, 'walltime_hours': 20, 'execution_budget_seconds': 18 * 3600,
         'minimum_break_hours': 4, 'automatic_requeue': False, 'automatic_next_job': False,
         'dependency': None, 'spacing_after_job_ids': ['311897'], 'tasks': [],
         'runtime_admission': '64 validation images including the 32 largest; 2x p95 per-image time x 7504 + 30min; must fit remaining total budget',
         'known_limits': ['Country-label scoring replaces GPS-distance scoring because this dataset has no GPS truth',
                          'Only inference on released weights; not reproduction of author training or original benchmark scores'],
         'deferred': {'gaea': 'CPU preparation failed with Disk quota exceeded downloading the 7B base. Partial files cleaned; no automatic retry.',
                      'geoagent': '2048-token reasoning; no credible full-test timing within 20h yet',
                      'hologeo': '3000-token reasoning; no credible full-test timing within 20h yet',
                      'globe': 'Separate vLLM stack and 512-token reasoning; no short-run timing proof yet'}}
    gps = json.loads((ROOT / 'artifacts/geobench_gps_deployment.json').read_text())
    ps = next(s for s in gps['specs'] if s['key'] == 'plonk')
    specs = {'plonk': ps}
    common = ['--prepared', prepared, '--data-root', data]
    official = REMOTE_ROOT + '/third_party/geobench_plonk_' + ps['official_revision'][:12]
    weights = REMOTE_ROOT + '/models/geobench/plonk_' + ps['weights']['revision'][:12]
    geometry = source + '/paper_specs/countries.geojson'
    streetclip = REMOTE_ROOT + '/models/foundation_v3/streetclip_e3561ba2ad9b'
    args = ['--spec', source + '/paper_specs/plonk.json', '--official', official, '--weights', weights]
    c['tasks'].append({'key': 'plonk', 'spec': source + '/paper_specs/plonk.json',
        'official': official, 'weights': weights, 'geometry': geometry, 'streetclip': streetclip,
        'output': output + '/plonk/test',
        'prepare': [py, '-m', 'geofusion.geobench_gps', 'download', *args],
        'evaluate': [py, '-m', 'geofusion.geobench_gps', 'evaluate', *args, *common,
                     '--geometry', geometry, '--streetclip', streetclip, '--output', output + '/plonk/test']})
    stage = ROOT / 'tmp' / name
    stage.mkdir(parents=True)
    inventory = {}
    for folder in ('geobaseline', 'geofusion'):
        for p in (ROOT / folder).glob('*.py'):
            inventory[p.relative_to(ROOT).as_posix()] = p
    for p in (ROOT / 'artifacts/streetclip_visual_split_20261110').glob('*'):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()] = p
    for relative in ('hpc/environment.sh', 'hpc/resource_policy.json', 'hpc/prepare_paper_campaign.py',
                     'hpc/prepare_recent_short_papers.py', 'hpc/submit_short_paper_job.py',
                     'configs/geopaper_native_20261124.json',
                     'tests/test_short_paper_job.py', 'tests/test_paper_campaign.py', 'tests/test_geobench.py',
                     'tests/test_recent_paper_short_job.py', 'tests/test_geopaper_native.py', 'tests/test_geobench_peft.py'):
        inventory[relative] = ROOT / relative
    for key, spec in specs.items():
        p = stage / (key + '.json')
        p.write_text(json.dumps(spec, indent=2), encoding='utf-8')
        inventory['paper_specs/' + key + '.json'] = p
    inventory['paper_specs/countries.geojson'] = ROOT / 'analysis/geoguessr_report_20261120/primary_sources/naturalearth_map_units.geojson'
    config_path = stage / 'short_job.json'
    config_path.write_text(json.dumps(c, indent=2), encoding='utf-8')
    inventory['short_job.json'] = config_path
    hashes = {k: digest(p) for k, p in inventory.items()}
    archive = stage / 'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for key, path in inventory.items():
            tar.add(path, arcname=key, recursive=False)
    uploaded = upload(archive, REMOTE_ROOT + '/tmp/' + name + '.tar.gz')
    # One login-node CPU preparation process; no new GPU allocation or Slurm job.
    result = remote_python(f'''
from pathlib import Path
import hashlib,json,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();source=Path({source!r});out=Path({output!r})
assert source.resolve().is_relative_to(root) and out.resolve().is_relative_to(root)
source.mkdir();out.mkdir()
expected={hashes!r}
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{m.name for m in tar.getmembers()}}==set(expected)
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in expected.items():
 with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
(source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
with (out/'cpu_preparation.log').open('w') as log:
 r=subprocess.run(['python3',str(source/'hpc/prepare_recent_short_papers.py'),'--config',str(source/'short_job.json')],
  stdout=log,stderr=subprocess.STDOUT,timeout=2100)
if r.returncode:raise RuntimeError((out/'cpu_preparation.log').read_text()[-5000:])
r=subprocess.run(['python3',str(source/'hpc/submit_short_paper_job.py'),'--config',str(source/'short_job.json')],
 capture_output=True,text=True,timeout=240)
if r.returncode:raise RuntimeError(r.stdout+r.stderr)
print(r.stdout.strip().splitlines()[-1])
''', timeout=2400)
    result['source_archive_sha256'] = uploaded['sha256']
    receipt_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'outputs/paper_pipeline_survey_20261207/recent_short_job.json').write_text(json.dumps(c, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
