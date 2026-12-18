"""CPU-only asset preparation after upload; never allocates GPUs or submits jobs."""
import argparse
import json
import os
from pathlib import Path


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, AutoTokenizer
    from geobaseline.io import file_sha256, load_json
    from geofusion.geographic_cue_pipeline import setup
    from geofusion.geographic_cue_teacher import teacher_directory, teacher_provenance
    from geofusion.durable_json import atomic_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    c = load_json(args.config)
    setup(c)
    directory = teacher_directory(c)
    if not (directory / 'model.safetensors').is_file() or not (directory / 'verified_weights.json').is_file():
        raise RuntimeError('Existing pinned teacher weights are required; this utility downloads no model weights')
    snapshot_download(c['teacher']['repo'], revision=c['teacher']['revision'], local_dir=str(directory),
        allow_patterns=['tokenizer*.json', 'tokenizer.model', 'spiece.model', 'special_tokens_map.json', 'added_tokens.json'],
        token=False, max_workers=2)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    AutoImageProcessor.from_pretrained(str(directory), local_files_only=True, use_fast=False)
    tokens = tokenizer(['a street with buildings'], padding='max_length', max_length=64,
                       truncation=True, return_tensors='pt')
    if tokens['input_ids'].shape != (1, 64):
        raise RuntimeError('Teacher tokenizer preflight failed')
    result = {'teacher': teacher_provenance(c), 'cpu_only': True, 'submitted': False,
              'model_weights_downloaded': False, 'config_sha256': file_sha256(args.config),
              'gpu_inference_verified': False, 'full_weak_label_quality_verified': False}
    marker = Path(c['root']) / 'logs/geographic_cue_pilot_20261210.assets.json'
    atomic_json(marker, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
