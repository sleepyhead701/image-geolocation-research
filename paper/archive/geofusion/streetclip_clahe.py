"""Luminance-only CLAHE for the four fixed E2 crops, with resumable features."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Subset

from geobaseline.io import file_sha256, load_json
from geobaseline.preprocessing import NARROW_UI, WIDE_UI, mask_interface
from .cache import canonical_hash
from .foundation_cache import RawImages, collate_images
from .residual_cache import atomic_json
from .streetclip_views import clip_views, overlapping_tiles


CLAHE = {'clip_limit': 2., 'tile_grid': [8, 8], 'luminance_blend': .5,
         'color_space': 'OpenCV RGB-Lab; modify L only before inverse conversion',
         'ui': 'Mask once before crop; restore original masked pixels after conversion',
         'padding': 'CLAHE before 336x336 letterbox, so no padding in histograms'}


def scene_mask(size):
    width, height = size
    mask = Image.new('L', size, 255)
    draw = ImageDraw.Draw(mask)
    for x0, y0, x1, y1 in (WIDE_UI if width/height >= 1.8 else NARROW_UI):
        draw.rectangle((int(x0*width), int(y0*height),
            min(width-1, int(x1*width)-1), min(height-1, int(y1*height)-1)), fill=0)
    return mask


def luminance_clahe(rgb, valid, config=CLAHE):
    rgb = np.asarray(rgb, dtype=np.uint8)
    valid = np.asarray(valid) > 0
    if rgb.shape[:2] != valid.shape:
        raise ValueError('CLAHE mask must match the crop')
    if not valid.any() or config['luminance_blend'] == 0:
        return Image.fromarray(rgb.copy())
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    original_ab = lab[..., 1:].copy()
    equalizer = cv2.createCLAHE(clipLimit=config['clip_limit'], tileGridSize=tuple(config['tile_grid']))
    enhanced = equalizer.apply(lab[..., 0])
    alpha = config['luminance_blend']
    lab[..., 0] = np.rint((1-alpha)*lab[..., 0].astype(np.float32) + alpha*enhanced).clip(0,255).astype('uint8')
    if not np.array_equal(original_ab, lab[..., 1:]):
        raise ValueError('CLAHE modified chromatic channels')
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    result[~valid] = rgb[~valid]
    return Image.fromarray(result)


def processed_tiles(image, config=CLAHE):
    masked = mask_interface(image.convert('RGB'))
    masks = overlapping_tiles(scene_mask(image.size))
    return [luminance_clahe(tile, valid, config)
            for tile, valid in zip(overlapping_tiles(masked), masks)]


@torch.inference_mode()
def encode_tiles(images, model, processor, device):
    tiles = [tile for image in images for tile in processed_tiles(image)]
    features = torch.cat([clip_views(tiles[i:i+16], model, processor, device, 336)
                          for i in range(0, len(tiles), 16)])
    return features.reshape(len(images), 4, -1)


@torch.inference_mode()
def build_clahe_cache(directory, rows, image_root, model, processor, device, provenance,
                      *, workers=4, batch_size=8):
    from . import streetclip_views
    from geobaseline import preprocessing
    cv2.setNumThreads(1)
    spec = {'provenance': provenance, 'config': CLAHE, 'opencv': cv2.__version__,
        'paths_sha256': canonical_hash([r['relative_path'] for r in rows]),
        'source_sha256': file_sha256(__file__),
        'views_sha256': file_sha256(streetclip_views.__file__),
        'masking_sha256': file_sha256(preprocessing.__file__)}
    fingerprint = canonical_hash(spec)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json') != spec:
        raise ValueError('CLAHE cache specification changed')
    atomic_json(directory/'spec.json', spec)
    path = directory/'crops.npy'
    if (directory/'complete.json').exists():
        complete = load_json(directory/'complete.json')
        if (complete['fingerprint'] != fingerprint or complete['images'] != len(rows)
                or complete['sha256'] != file_sha256(path)
                or np.load(path, mmap_mode='r').shape != (len(rows), 4, 768)):
            raise ValueError('Completed CLAHE cache changed')
        return complete
    progress_path = directory/'progress.json'
    progress = load_json(progress_path) if progress_path.exists() else {'completed': 0, 'fingerprint': fingerprint}
    if progress['fingerprint'] != fingerprint or not 0 <= progress['completed'] <= len(rows):
        raise ValueError('CLAHE cache resume fingerprint changed')
    done = progress['completed']
    values = np.load(path, mmap_mode='r+') if path.exists() else None
    if done and values is None:
        raise ValueError('Committed CLAHE features are missing')
    loader = DataLoader(Subset(RawImages(image_root, rows), range(done, len(rows))),
        batch_size=batch_size, num_workers=workers, shuffle=False, collate_fn=collate_images)
    for step, (images, indices) in enumerate(loader):
        if indices != list(range(done, done+len(images))):
            raise ValueError('CLAHE feature row order changed')
        # RawImages already verifies each decoded file against its manifest SHA.
        encoded = encode_tiles(images, model, processor, device).float().cpu().numpy()
        if (encoded.shape != (len(images), 4, 768) or not np.isfinite(encoded).all()
                or not np.allclose(np.linalg.norm(encoded, axis=-1), 1., atol=.001)):
            raise ValueError('Invalid CLAHE embeddings')
        if values is None:
            values = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(len(rows), 4, 768))
        if values.shape != (len(rows), 4, 768):
            raise ValueError('CLAHE feature shape changed')
        values[done:done+len(images)] = encoded
        values.flush()
        done += len(images)
        atomic_json(progress_path, {'completed': done, 'fingerprint': fingerprint})
        if step == 0 or step % 100 == 0 or done == len(rows):
            print({'stage': 'clahe_features', 'seed': provenance['seed'], 'completed': done, 'total': len(rows)}, flush=True)
    if done != len(rows) or values is None:
        raise ValueError('Incomplete CLAHE features')
    del values
    complete = {'spec': spec, 'fingerprint': fingerprint, 'images': done, 'sha256': file_sha256(path)}
    atomic_json(directory/'complete.json', complete)
    return complete
