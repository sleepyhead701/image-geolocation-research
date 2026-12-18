"""Build a locally reviewable immutable job bundle. Contains no submission path."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(destination):
    from geofusion.geographic_cue_pipeline import validate_config
    from geofusion.geographic_cues import validate_bank
    config = json.loads((ROOT / 'configs/geographic_cue_pilot_20261210.json').read_text(encoding='utf-8'))
    bank = json.loads((ROOT / 'configs/geographic_cues_v1.json').read_text(encoding='utf-8'))
    validate_config(config)
    cue_ids = validate_bank(bank)
    batch_text = (ROOT / 'hpc/run_geographic_cue_pilot_35gb.sbatch').read_text(encoding='utf-8')
    for option, key in [('time', 'time'), ('gres', 'gpu'), ('job-name', 'job_name'),
                        ('cpus-per-task', 'cpus'), ('mem', 'memory'), ('qos', 'qos')]:
        expected = ('gpu:' if option == 'gres' else '') + str(config['slurm'][key])
        if not re.search(r'^#SBATCH --' + re.escape(option) + '=' + re.escape(expected) + r'\s*$', batch_text, re.M):
            raise ValueError('Batch script disagrees with reviewed config: ' + option)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for folder in ('geobaseline', 'geofusion'):
        for path in (ROOT / folder).glob('*.py'):
            inventory[path.relative_to(ROOT).as_posix()] = path
    for path in (ROOT / 'artifacts/streetclip_visual_split_20261110').iterdir():
        if path.is_file():
            inventory[path.relative_to(ROOT).as_posix()] = path
    for name in ('configs/geographic_cues_v1.json', 'hpc/run_geographic_cue_pilot_35gb.sbatch',
                 'hpc/prepare_geographic_cue_assets.py', 'hpc/environment.sh',
                 'tests/test_geographic_cues.py', 'tests/test_image_consistency.py', 'tests/test_osv_adapt.py'):
        inventory[name] = ROOT / name
    # Hash all Python dependencies rather than only the newly edited entrypoint.
    config['implementation_sha256'] = {name: sha(path) for name, path in sorted(inventory.items()) if name.endswith('.py')}
    rendered_config = destination / 'geographic_cue_pilot_20261210.json'
    rendered_config.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    inventory['configs/geographic_cue_pilot_20261210.json'] = rendered_config
    # Canonical line endings for review hashes and the Linux batch script.
    contents = {}
    for name, path in sorted(inventory.items()):
        data = path.read_bytes()
        # Prepared metadata is content-addressed: even JSON line endings are
        # part of labels_sha256. Never normalize any dataset artifact bytes.
        if not name.startswith('artifacts/') and path.suffix in ('.py', '.sh', '.sbatch', '.json'):
            data = data.replace(b'\r\n', b'\n')
        contents[name] = data
    # Implementation fingerprints must match the actual normalized bundle bytes.
    config['implementation_sha256'] = {name: hashlib.sha256(data).hexdigest()
                                       for name, data in contents.items() if name.endswith('.py')}
    contents['configs/geographic_cue_pilot_20261210.json'] = (json.dumps(config, indent=2) + '\n').encode()
    rendered_config.write_bytes(contents['configs/geographic_cue_pilot_20261210.json'])
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    contents['snapshot_sha256.json'] = (json.dumps(hashes, indent=2) + '\n').encode()
    archive = destination / 'source.tar.gz'
    with archive.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as tar:
            for name, data in sorted(contents.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith(('.sh', '.sbatch')) else 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    (destination / 'run_geographic_cue_pilot_35gb.sbatch').write_bytes(contents['hpc/run_geographic_cue_pilot_35gb.sbatch'])
    (destination / 'geographic_cues_v1.json').write_bytes(contents['configs/geographic_cues_v1.json'])
    review = {'status': 'DRAFT_NOT_SUBMITTED', 'job_id': None,
              'requires_explicit_user_review_before_submission': True,
              'train_arms': config['train_arms'], 'baseline_retraining': False,
              'baseline_reference': config['baseline'], 'secondary_reference': config['secondary_reference'],
              'initialization': config['warmup_policy'], 'seed': config['seed'],
              'split_counts': config['split_counts'], 'cue_ids': cue_ids, 'cue_groups': len(bank['groups']),
              'teacher': config['teacher'], 'pseudo_labels': config['pseudo_labels'],
              'human_label_review_completed': False, 'loss': 'LA-CE(tau=0.5) + 0.1 * masked cue BCE',
              'sample_weighting': False, 'train_images_filtered': False,
              'runtime_forecast': None, 'internal_timeout': None, 'slurm': config['slurm'],
              'sharing': 'One project job/MIG at a time; four-hour gap; schedule from fresh Slurm state after approval',
              'hpc_preflight': 'NOT_VERIFIED_SSH_TIMEOUT', 'real_teacher_gpu_probe': 'NOT_RUN',
              'submission_functionality_in_builder': False,
              'source_archive': str(archive.resolve()), 'source_archive_sha256': sha(archive),
              'files_sha256': hashes,
              'execution_stages': ['frozen_teacher_train_only_pseudo_labels', 'fit_new_cue_arm_six_epochs',
                                   'fresh_global_four_crop_features', 'fit_classwise_reranker',
                                   'seal_validation_selection', 'full_test_7504_and_compare_readonly_baselines'],
              'limitations': ['Weak automatically generated attributes, not human-verified explanations',
                              'No OCR/script or driving-side cues in this first bank',
                              'No claim of improved country accuracy before evaluation'],
              'cpu_asset_preparation_command_after_upload': [config['python'], '-m', 'hpc.prepare_geographic_cue_assets',
                  '--config', config['source'] + '/configs/geographic_cue_pilot_20261210.json']}
    (destination / 'REVIEW.json').write_text(json.dumps(review, indent=2) + '\n', encoding='utf-8')
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/geographic_cue_pilot_20261210/review')
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps({key: result[key] for key in ('status', 'train_arms', 'baseline_retraining', 'job_id',
        'source_archive', 'source_archive_sha256', 'hpc_preflight')}, indent=2))


if __name__ == '__main__':
    main()
