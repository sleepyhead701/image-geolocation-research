from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from geobaseline.io import file_sha256, load_json
from geofusion import streetclip_clahe as processing
from geofusion import streetclip_crop_experiments as task
from geofusion import streetclip_clahe_recovery as recovery
from geofusion.residual_cache import atomic_json


@pytest.fixture
def completed(tmp_path, monkeypatch):
    from PIL import Image
    images = tmp_path/'images'
    images.mkdir()
    rows = []
    for i in range(3):
        path = images/f'{i}.png'
        Image.new('RGB', (40,20), (10+i,20,30)).save(path)
        rows.append({'relative_path':path.name, 'sha256':file_sha256(path)})
    monkeypatch.setattr(processing, 'encode_tiles', lambda images,*args:
        normalize(torch.ones(len(images),4,768),dim=-1))
    provenance = {'seed':406, 'manifest_sha256':task.MANIFEST, 'fixed_checkpoint':'sha256'}
    directory = tmp_path/'old/seed_406'
    processing.build_clahe_cache(directory, rows, images, None, None, torch.device('cpu'),
                                provenance, workers=0, batch_size=2)
    return directory, rows, provenance


def test_prepare_reuses_complete_seed_without_encoder_or_old_writes(completed, tmp_path, monkeypatch):
    from geofusion import foundation_backbones
    directory, rows, provenance = completed
    before = {p.name:(file_sha256(p),p.stat().st_mtime_ns) for p in directory.iterdir()}

    def fail(*args, **kwargs):
        raise AssertionError('A complete reused cache must not load or run an encoder')

    monkeypatch.setattr(foundation_backbones, 'load_encoder', fail)
    monkeypatch.setattr(processing, 'build_clahe_cache', fail)
    args = SimpleNamespace(output=tmp_path/'new',reuse_clahe_root=directory.parent)
    args.output.mkdir()
    path = task.prepare_clahe(args,406,rows,{'406':{'fixed_checkpoint':'sha256'}},torch.device('cpu'))
    assert path == directory.resolve()/'crops.npy'
    receipt = load_json(args.output/'reused_clahe_seed_406.json')
    assert receipt['read_only'] and not receipt['reextracted'] and receipt['images']==len(rows)
    assert before == {p.name:(file_sha256(p),p.stat().st_mtime_ns) for p in directory.iterdir()}


@pytest.mark.parametrize('change',['checkpoint','row_order','bytes','metadata','dtype'])
def test_reuse_rejects_wrong_provenance_or_damaged_features(completed, change):
    directory, rows, provenance = completed
    expected_error = 'provenance'
    if change == 'checkpoint':
        provenance = dict(provenance,fixed_checkpoint='other-checkpoint')
    elif change == 'row_order':
        rows = list(reversed(rows))
    elif change == 'metadata':
        spec = load_json(directory/'spec.json')
        spec['opencv'] = 'other-version'
        atomic_json(directory/'spec.json',spec)
    elif change == 'bytes':
        values = np.load(directory/'crops.npy',mmap_mode='r+')
        values[0,0,0] += 1.
        values.flush()
        del values
        expected_error = 'bytes'
    else:
        values = np.load(directory/'crops.npy').astype(np.float64)
        np.save(directory/'crops.npy',values)
        complete = load_json(directory/'complete.json')
        complete['sha256'] = file_sha256(directory/'crops.npy')
        atomic_json(directory/'complete.json',complete)
        expected_error = 'format'
    with pytest.raises(ValueError,match=expected_error):
        recovery.reuse_clahe_cache(directory,rows,provenance)
