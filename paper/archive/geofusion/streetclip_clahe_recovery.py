"""Validate completed CLAHE inputs without writing to the original run."""
from pathlib import Path

import cv2
import numpy as np

from geobaseline import preprocessing
from geobaseline.io import file_sha256, load_json
from . import streetclip_clahe, streetclip_views
from .cache import canonical_hash


def reuse_clahe_cache(directory, rows, provenance):
    directory = Path(directory)
    expected = {'provenance': provenance, 'config': streetclip_clahe.CLAHE,
        'opencv': cv2.__version__,
        'paths_sha256': canonical_hash([row['relative_path'] for row in rows]),
        'source_sha256': file_sha256(streetclip_clahe.__file__),
        'views_sha256': file_sha256(streetclip_views.__file__),
        'masking_sha256': file_sha256(preprocessing.__file__)}
    complete = load_json(directory/'complete.json')
    fingerprint = canonical_hash(expected)
    if (load_json(directory/'spec.json') != expected or complete['spec'] != expected
            or complete['fingerprint'] != fingerprint or complete['images'] != len(rows)):
        raise ValueError('Reusable CLAHE cache provenance differs')
    path = directory/'crops.npy'
    if file_sha256(path) != complete['sha256']:
        raise ValueError('Reusable CLAHE feature bytes changed')
    values = np.load(path, mmap_mode='r')
    if values.shape != (len(rows), 4, 768) or values.dtype != np.float32:
        raise ValueError('Reusable CLAHE feature format differs')
    for start in range(0, len(values), 2048):
        batch = values[start:start+2048]
        if (not np.isfinite(batch).all()
                or not np.allclose(np.linalg.norm(batch, axis=-1), 1., atol=.001)):
            raise ValueError('Reusable CLAHE features are invalid')
    return {'path': str(path.resolve()), 'seed': provenance['seed'],
        'images': len(rows), 'bytes': path.stat().st_size, 'fingerprint': fingerprint,
        'sha256': complete['sha256'], 'read_only': True, 'reextracted': False,
        'metadata_sha256': {name: file_sha256(directory/name)
                            for name in ('spec.json', 'complete.json')}}
