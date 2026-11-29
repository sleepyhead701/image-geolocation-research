"""Verify private Release checkpoint downloads without loading PyTorch weights."""
import argparse
import hashlib
import json
from pathlib import Path
import re


SEEDS = (406, 407, 408)


def verify(directory, seed=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'checkpoint_manifest.json').read_text(encoding='utf-8'))
    entries = manifest['checkpoints']
    if (manifest.get('schema_version') != 1 or len(entries) != 3
            or {entry['seed'] for entry in entries} != set(SEEDS)):
        raise ValueError('Expected the complete three-seed checkpoint manifest')
    sums = []
    for entry in entries:
        name = f"streetclip_lora672_seed_{entry['seed']}.pt"
        if (entry['filename'] != name
                or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])
                or not isinstance(entry['bytes'], int) or entry['bytes'] <= 0):
            raise ValueError('Invalid checkpoint manifest entry')
        sums.append(f"{entry['sha256']}  {name}")
    actual_sums = (directory / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    if actual_sums != sums:
        raise ValueError('SHA256SUMS differs from checkpoint_manifest.json')
    verified = []
    for entry in entries:
        if seed is not None and entry['seed'] != seed:
            continue
        path = directory / entry['filename']
        if path.stat().st_size != entry['bytes']:
            raise ValueError('Incomplete or changed download: ' + path.name)
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if checksum != entry['sha256']:
            raise ValueError('SHA256 mismatch: ' + path.name)
        verified.append(path.name)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('checkpoints'))
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    for name in verify(args.directory, args.seed):
        print('OK ' + name)


if __name__ == '__main__':
    main()
