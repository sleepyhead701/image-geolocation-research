"""Download existing predictions for report analyses; no model execution."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'hpc'))
from deploy_gated_v2 import SSH

locations = {
    'baseline': 'geobench_20261121_143145/ours/seed_{seed}/test',
    'full_train': 'lt_soups_matched_ablations_20261207_164003_full_train/seed_{seed}/ltsoups_rerank/test',
    'kmeans': 'lt_soups_tau05_reranker_20261203_155325/seed_{seed}/classifier_tau05_retrained_rerank/test',
    'geographic_cues': 'geographic_cue_pilot_20261210_review_v2/geographic_cues/test',
    'matched_baseline': 'consistency_pilot_20261208_155340/baseline/test',
    'consistency': 'consistency_pilot_20261208_155340/consistency/test',
}


def main():
    audit = json.loads((OUT / 'independent_prediction_audit.json').read_text(encoding='utf-8'))
    verified = {row['predictions'].split('/runs/', 1)[1]: row for row in audit['results'] if row['status'] == 'passed'}
    requested, mapping = [], {}
    for method, template in locations.items():
        for seed in ([406,407,408] if '{seed}' in template else [406]):
            relative = template.format(seed=seed)
            prediction = relative + '/predictions.csv'
            # Match the actual independently audited tree if legacy reranker folders differ.
            if prediction not in verified:
                prefix = relative.split('/seed_')[0]
                matches = [name for name in verified if name.startswith(prefix+'/')
                           and f'seed_{seed}/' in name and '/test/predictions.csv' in name
                           and ('rerank' in name) and 'baseline' not in name]
                if method == 'kmeans':
                    matches = [name for name in matches if 'retrained' in name]
                if method == 'full_train':
                    matches = [name for name in matches if '/ltsoups_rerank/' in name]
                assert len(matches) == 1, (method, seed, prediction, matches)
                prediction = matches[0]; relative = prediction.rsplit('/',1)[0]
            row = verified[prediction]
            assert row['status'] == 'passed'
            mapping[method+'/'+str(seed)] = {'predictions':prediction,'metrics':relative+'/metrics.json',
                'predictions_sha256':row['predictions_sha256'],'metrics_sha256':row['metrics_sha256']}
            requested.extend([prediction,relative+'/metrics.json'])
    archive = OUT / 'paired_inputs.tar.gz'
    command = 'tar -czf - -C /datastore/binhvp/DinhThienPhuc/runs ' + ' '.join(shlex.quote(x) for x in requested)
    with archive.open('wb') as handle:
        subprocess.run([*SSH, command], stdout=handle, check=True, timeout=100)
    target = OUT / 'paired_inputs'; target.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            assert member.isfile() and (target/member.name).resolve().is_relative_to(target.resolve())
        tar.extractall(target, filter='data')
    for value in mapping.values():
        for key in ['predictions','metrics']:
            with (target/value[key]).open('rb') as handle:
                assert hashlib.file_digest(handle,'sha256').hexdigest() == value[key+'_sha256']
    (OUT/'paired_inputs_index.json').write_text(json.dumps(mapping,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'verified_files':len(requested),'archive_bytes':archive.stat().st_size,'output':str(target)}))


if __name__ == '__main__':
    main()
