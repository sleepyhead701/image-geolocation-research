"""Resume-safe frozen-baseline feature/logit cache; no label-derived features."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF

from geobaseline.io import file_sha256
from geobaseline.model import build_model
from geobaseline.preprocessing import prepare_image, MEAN, STD, PREPROCESSING_VERSION
from .cache import canonical_hash
from .residual import load_country_baseline, RESIDUAL_VERSION


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


class VerifiedSceneDataset(Dataset):
    def __init__(self, root, rows, config):
        self.root, self.rows, self.config = Path(root), rows, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (self.root/row['relative_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Image bytes changed: '+row['relative_path'])
        with Image.open(io.BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            image = prepare_image(image, self.config['width'], self.config['height'], self.config['mask_ui'])
        return TF.normalize(TF.to_tensor(image), MEAN, STD), index


def build_global_cache(baseline_path, root, prepared, labels, rows, summary, output, device,
                       batch_size=64, workers=4, smoke=False):
    checkpoint, signature = load_country_baseline(baseline_path, labels, summary)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = {'version': RESIDUAL_VERSION, 'baseline_sha256': file_sha256(baseline_path),
            'baseline_state_signature': signature, 'manifest_sha256': summary['manifest_sha256'],
            'preprocessing_version': PREPROCESSING_VERSION, 'smoke_run': smoke,
            'paths_sha256': canonical_hash([r['relative_path'] for r in rows]),
            'amp': True, 'implementation_sha256': {
                name: file_sha256(Path(__file__).resolve().parents[1]/name)
                for name in ['geofusion/residual_cache.py', 'geofusion/residual.py',
                             'geobaseline/model.py', 'geobaseline/preprocessing.py']}}
    fingerprint = canonical_hash(spec)
    spec_path = output/'spec.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError('Frozen cache provenance changed; use a new suite directory')
    atomic_json(spec_path, spec)
    complete = output/'cache.json'
    if complete.exists():
        meta = json.loads(complete.read_text())
        if meta['fingerprint'] != fingerprint:
            raise ValueError('Global cache fingerprint mismatch')
        for name, expected in meta['sha256'].items():
            if file_sha256(output/name) != expected:
                raise ValueError('Global cache bytes changed: '+name)
        print(json.dumps({'stage':'global_cache_reused','images':len(rows)}), flush=True)
        return meta
    progress = output/'progress.json'
    prior_progress = json.loads(progress.read_text()) if progress.exists() else {'completed':0,'fingerprint':fingerprint}
    if prior_progress.get('fingerprint')!=fingerprint:
        raise ValueError('Global cache progress fingerprint differs')
    done = prior_progress['completed']
    if done < 0 or done > len(rows):
        raise ValueError('Invalid cache progress')
    arrays = {}
    for name, width in [('scene_features.npy',1280),('baseline_logits.npy',len(labels))]:
        path = output/name
        arrays[name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                                                dtype=np.float32, shape=(len(rows),width))
        if arrays[name].shape != (len(rows),width) or arrays[name].dtype != np.float32:
            raise ValueError('Frozen cache array schema mismatch')
    model = build_model(len(labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint['model'])
    model.requires_grad_(False).eval()
    config = checkpoint['config']
    del checkpoint
    data = VerifiedSceneDataset(root, rows, config)
    loader = DataLoader(Subset(data, list(range(done,len(rows)))), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=device.type == 'cuda')
    print(json.dumps({'stage':'global_cache','recovered':done,'total':len(rows)}), flush=True)
    with torch.inference_mode():
        for step, (images, indices) in enumerate(loader):
            if indices[0].item() != done:
                raise RuntimeError('Global cache row order changed')
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                g = model.avgpool(model.features(images)).flatten(1)
                logits = model.classifier(g)
            n = len(indices)
            arrays['scene_features.npy'][done:done+n] = g.float().cpu().numpy()
            arrays['baseline_logits.npy'][done:done+n] = logits.float().cpu().numpy()
            done += n
            for a in arrays.values():
                a.flush()
            atomic_json(progress, {'completed':done,'fingerprint':fingerprint})
            if step == 0 or (step+1) % 50 == 0 or done == len(rows):
                print(json.dumps({'stage':'global_cache','completed':done,'total':len(rows)}), flush=True)
    if done != len(rows):
        raise RuntimeError('Incomplete frozen baseline cache')
    atomic_json(output/'paths.json', [r['relative_path'] for r in rows])
    meta = {'spec':spec,'fingerprint':fingerprint,'images':len(rows),'smoke_run':smoke,
            'sha256':{name:file_sha256(output/name) for name in [*arrays,'paths.json']}}
    atomic_json(complete, meta)
    del arrays, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return meta
