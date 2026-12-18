import json
from pathlib import Path
import pytest

from geofusion.durable_json import atomic_json
from geofusion.lt_soups_recovery import reset_torn_cache


def test_metadata_sync_error_preserves_previous_commit(tmp_path, monkeypatch):
    p = tmp_path / 'complete.json'
    atomic_json(p, {'old': True})
    original = p.read_bytes()
    def disk_error(fd):
        raise OSError('Disk quota exceeded during fsync')
    monkeypatch.setattr('geofusion.durable_json.os.fsync', disk_error)
    with pytest.raises(OSError, match='quota'):
        atomic_json(p, {'new': True})
    assert p.read_bytes() == original
    assert not p.with_name('complete.json.tmp').exists()


def test_empty_cache_metadata_requires_matching_spec_and_restarts_at_zero(tmp_path):
    spec = {'seed': 407, 'merged_sha256': 'pinned'}
    atomic_json(tmp_path / 'spec.json', spec)
    for name in ('progress.json', 'paths.json', 'complete.json'):
        (tmp_path / name).touch()
    data = tmp_path / 'global.npy'
    data.write_bytes(b'preserve allocated array')
    with pytest.raises(ValueError, match='another model'):
        reset_torn_cache(tmp_path, {**spec, 'seed': 408})
    reset_torn_cache(tmp_path, spec)
    assert json.loads((tmp_path / 'progress.json').read_text())['completed'] == 0
    assert not (tmp_path / 'complete.json').exists()
    assert data.read_bytes() == b'preserve allocated array'
    assert all((tmp_path / 'empty_metadata_before_recovery' / n).exists()
               for n in ('progress.json', 'paths.json', 'complete.json'))


def test_recovery_refuses_to_discard_valid_metadata(tmp_path):
    atomic_json(tmp_path / 'spec.json', {})
    for name in ('progress.json', 'paths.json', 'complete.json'):
        atomic_json(tmp_path / name, {})
    with pytest.raises(ValueError, match='confirmed empty'):
        reset_torn_cache(tmp_path, {})
