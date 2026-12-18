import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from geobaseline.io import file_sha256
from geofusion.external_osv5m import ISO_LABEL
from geofusion.external_dedup import NearIndex, fingerprint, register, screen
from geofusion.external_geometry import prepared_image, geometric_match


def test_iso_labels_are_exact_and_do_not_merge_unseen_countries():
    import json
    root=Path(__file__).resolve().parents[1]
    path=next(p for p in [root/'artifacts/visual_split/labels.json',root/'artifacts/streetclip_visual_split_20261110/labels.json'] if p.exists())
    labels=json.loads(path.read_text())
    assert len(ISO_LABEL)==124 and set(ISO_LABEL.values())==set(labels)
    assert ISO_LABEL['RE']=='Reunion' and ISO_LABEL['FR']=='France'
    assert 'XK' not in ISO_LABEL and 'KZ' not in ISO_LABEL


def test_dedup_finds_resized_reencoded_image_and_is_country_blind(tmp_path):
    rng=np.random.default_rng(406)
    image=Image.fromarray(rng.integers(0,256,(120,240,3),dtype='uint8'))
    image.save(tmp_path/'old.png')
    image.resize((480,240),Image.Resampling.BILINEAR).save(tmp_path/'new.jpg',quality=96)
    a=fingerprint(tmp_path,{'relative_path':'old.png','sha256':file_sha256(tmp_path/'old.png'),'label':'A'})
    b=fingerprint(tmp_path,{'relative_path':'new.jpg','sha256':file_sha256(tmp_path/'new.jpg'),'label':'B'})
    seen,pixels={},{}
    indexes=[NearIndex() for _ in range(3)]
    register(a,'old:old.png',seen,pixels,indexes)
    assert screen(a,seen,pixels,indexes)['reason']=='byte_duplicate'
    match=screen(b,seen,pixels,indexes)
    assert match is not None and match['reason']=='near_duplicate_candidate'
    assert match['reference']=='old:old.png'


def test_decoded_hash_detects_container_change(tmp_path):
    im=Image.new('RGB',(200,100),(23,77,122))
    im.save(tmp_path/'a.png',compress_level=1)
    im.save(tmp_path/'b.png',compress_level=9)
    get=lambda name:fingerprint(tmp_path,{'relative_path':name,'sha256':file_sha256(tmp_path/name)})
    a,b=get('a.png'),get('b.png')
    assert a['sha256']!=b['sha256'] and a['pixel_sha256']==b['pixel_sha256']
    seen,pixels={},{}
    indexes=[NearIndex() for _ in range(3)]
    register(a,'old:a',seen,pixels,indexes)
    assert screen(b,seen,pixels,indexes)['reason']=='decoded_pixel_duplicate'


def test_footer_redaction_precedes_cropping_and_preserves_scene():
    from geobaseline.preprocessing import FILL
    image=Image.new('RGB',(400,224),(255,255,255))
    result=prepared_image(image,ui_masks=False)
    assert result.getpixel((200,209))==(255,255,255)
    assert result.getpixel((200,210))==FILL
    assert result.getpixel((200,223))==FILL
    assert image.getpixel((200,223))==(255,255,255)


def test_geometry_accepts_real_transformed_duplicate_and_rejects_unrelated_texture(tmp_path):
    rng=np.random.default_rng(408)
    noise=rng.integers(0,256,(512,800,3),dtype='uint8')
    original=Image.fromarray(noise)
    original.save(tmp_path/'original.png')
    original.resize((640,410),Image.Resampling.BILINEAR).save(tmp_path/'copy.jpg',quality=95)
    Image.fromarray(rng.integers(0,256,(512,800,3),dtype='uint8')).save(tmp_path/'other.png')
    assert geometric_match(tmp_path/'original.png',tmp_path/'copy.jpg')['confirmed']
    assert not geometric_match(tmp_path/'original.png',tmp_path/'other.png')['confirmed']
