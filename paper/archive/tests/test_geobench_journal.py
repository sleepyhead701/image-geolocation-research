import json
import pytest
pytest.importorskip('torch')
from geofusion.geobench_vlm import read_journal


def test_valid_json_without_commit_newline_is_recomputed(tmp_path):
    path=tmp_path/'predictions.jsonl'
    records=[{'relative_path':'a.jpg','sha256':'a'},{'relative_path':'b.jpg','sha256':'b'}]
    entries=[{'index':i,'relative_path':r['relative_path'],'image_sha256':r['sha256'],'fingerprint':'fixed'} for i,r in enumerate(records)]
    committed=(json.dumps(entries[0])+'\n').encode()
    path.write_bytes(committed+json.dumps(entries[1]).encode())
    result=read_journal(path,records,'fixed')
    assert set(result)=={0} and path.read_bytes()==committed


def test_committed_corruption_is_never_silently_dropped(tmp_path):
    path=tmp_path/'predictions.jsonl';path.write_bytes(b'broken\n')
    with pytest.raises(ValueError):read_journal(path,[],'fixed')


def test_another_manifest_or_duplicate_is_rejected(tmp_path):
    path=tmp_path/'predictions.jsonl'
    record={'relative_path':'a.jpg','sha256':'a'}
    entry={'index':0,'relative_path':'a.jpg','image_sha256':'a','fingerprint':'old'}
    path.write_text(json.dumps(entry)+'\n')
    with pytest.raises(ValueError):read_journal(path,[record],'new')
