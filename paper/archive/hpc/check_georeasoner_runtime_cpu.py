"""Import the pinned original Qwen code on CPU before using a GPU allocation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--config', type=Path)
    args = p.parse_args()
    root = Path('/datastore/binhvp/DinhThienPhuc').resolve()
    source, runs = args.source.resolve(), args.runs.resolve()
    assert source.is_relative_to(root/'projects') and runs.is_relative_to(root/'runs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['USE_TF'] = os.environ['USE_FLAX'] = '0'
    os.chdir(source)
    sys.path.insert(0, str(source))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    'matplotlib==3.10.7', 'numpy<2'], check=True)
    from geofusion.geopaper_assets import download_file
    config_file = args.config or Path(os.environ.get('GEO_NATIVE_CONFIG',
                                                    source/'configs/geopaper_native_20261125.json'))
    assert config_file.resolve().is_relative_to(source/'configs')
    config = json.loads(config_file.read_text())
    spec = config['models']['georeasoner']['base']
    base = root/'models/geopaper_native'/spec['directory']
    for entry in spec['files']:
        if not entry['rfilename'].endswith('.bin'):
            download_file(spec['repo'], spec['revision'], entry, base)
    # The original tokenizer imports this font at module scope, even when no
    # drawing is requested. Supply the same pinned HF file before importing it,
    # avoiding an unbounded automatic request to an unrelated CDN inside a job.
    font = {'rfilename': 'SimSun.ttf', 'size': 10499104,
            'lfs': {'sha256': 'ca4da082cd970f0c8abaa79f213ddcbc475f7b5afabcb81b385998f9ebfbb53f'}}
    sha = download_file(spec['repo'], spec['revision'], font, base)
    link = source/'SimSun.ttf'
    if link.exists():
        assert hashlib.file_digest(link.open('rb'), 'sha256').hexdigest() == sha
    else:
        link.symlink_to(base/'SimSun.ttf')
    from transformers import AutoTokenizer, __version__ as transformers_version
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    import torch
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=True)
    model_class = get_class_from_dynamic_module('modeling_qwen.QWenLMHeadModel', str(base), local_files_only=True)
    labels = json.loads((source/'artifacts/streetclip_visual_split_20261110/labels.json').read_text())
    sequences = [tuple(tokenizer.encode(label)+[tokenizer.im_end_id]) for label in labels]
    assert len(set(sequences)) == len(labels) == 124
    import zipfile
    adapter_root = root/'models/geopaper_native'/config['models']['georeasoner']['checkpoint']['directory']
    for stage in ('train_reason', 'train_loc'):
        with zipfile.ZipFile(adapter_root/(stage+'.zip')) as archive:
            vocab = archive.read(stage+'/qwen.tiktoken')
            assert hashlib.sha256(vocab).hexdigest() == hashlib.file_digest((base/'qwen.tiktoken').open('rb'),'sha256').hexdigest()
            text = archive.read(stage+'/tokenization_qwen.py').decode()
            assert "text += f'Picture {num_images}:'" in text
    from geofusion.geopaper_runtime import GeoReasonerHF
    query_probe = GeoReasonerHF.__new__(GeoReasonerHF)
    query_probe.tokenizer, query_probe.spec = tokenizer, config['models']['georeasoner']
    query = query_probe._query(Path('/verified_image.png'), 'verified prompt')
    if query_probe.spec.get('image_query_template') == 'released_checkpoint':
        assert query == 'Picture 1:<img>/verified_image.png</img>\nverified prompt'
    subprocess.run([sys.executable, str(source/'scripts/probe_georeasoner_release_cpu.py'),
                    '--base', str(base), '--adapters',
                    str(root/'models/geopaper_native'/config['models']['georeasoner']['checkpoint']['directory']),
                    '--output', str(runs/'cpu_adapter_release_probe')], check=True)
    with (root/'envs/geopaper_legacy/geopaper_environment_lock.txt').open('w') as stream:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
    report = {'cpu_only': True, 'model_allocated': False, 'torch': torch.__version__,
              'transformers': transformers_version, 'original_qwen_class': model_class.__name__,
              'tokenizer_loaded': True, 'candidate_token_sequences_distinct': 124,
              'font_sha256': sha, 'matplotlib': '3.10.7', 'full_gpu_preflight_still_required': True}
    report['release_adapter_probe_passed'] = True
    probe = json.loads((runs/'cpu_adapter_release_probe/passed.json').read_text())
    report['stacked_adapter_probe_passed'] = probe['stacked_adapter_probe_passed']
    report['config_sha256'] = hashlib.file_digest(config_file.open('rb'), 'sha256').hexdigest()
    report['released_vocab_matches_base'] = True
    report['image_query_template'] = query_probe.spec.get('image_query_template', 'pinned_base')
    (runs/'cpu_runtime_import.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
