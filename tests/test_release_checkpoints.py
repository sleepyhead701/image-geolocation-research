"""Release verification must reject corrupt weights and unsafe asset names."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'verify_checkpoints', Path(__file__).resolve().parents[1] / 'scripts/verify_checkpoints.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def assets(directory):
    entries = []
    for seed in (406, 407, 408):
        name = f'streetclip_lora672_seed_{seed}.pt'
        data = f'fixture seed {seed}'.encode()
        (directory / name).write_bytes(data)
        entries.append({'seed': seed, 'filename': name, 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest()})
    (directory / 'checkpoint_manifest.json').write_text(
        json.dumps({'schema_version': 1, 'checkpoints': entries}), encoding='utf-8')
    (directory / 'SHA256SUMS').write_text(
        ''.join(f"{entry['sha256']}  {entry['filename']}\n" for entry in entries), encoding='utf-8')
    return entries


def test_verify_release_then_reject_same_length_corruption(tmp_path):
    entries = assets(tmp_path)
    assert len(module.verify(tmp_path)) == 3
    assert module.verify(tmp_path, 407) == [entries[1]['filename']]
    path = tmp_path / entries[0]['filename']
    path.write_bytes(b'X' + path.read_bytes()[1:])
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        module.verify(tmp_path)


def test_reject_unsafe_name_or_inconsistent_checksums(tmp_path):
    entries = assets(tmp_path)
    (tmp_path / 'SHA256SUMS').write_text('incorrect', encoding='utf-8')
    with pytest.raises(ValueError, match='SHA256SUMS differs'):
        module.verify(tmp_path)
    entries[0]['filename'] = '../outside.pt'
    (tmp_path / 'checkpoint_manifest.json').write_text(
        json.dumps({'schema_version': 1, 'checkpoints': entries}), encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid checkpoint manifest'):
        module.verify(tmp_path)
