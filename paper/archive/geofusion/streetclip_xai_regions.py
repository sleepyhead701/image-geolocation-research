"""Image-only, prediction-conditioned region/feature selection for frozen LoRA.

Finer-CAM (CVPR 2025) changes the target to a class-versus-rivals margin.
Dense value-path pooling is inspired by Grad-ECLIP (2025/2026 extension).
This is an adaptation to a learned country classifier, not a reproduction of
Grad-ECLIP's text/region contrastive fine-tuning or a complete LeGrad method.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from geobaseline.io import file_sha256, load_json
from geobaseline.preprocessing import WIDE_UI, NARROW_UI, mask_interface
from .cache import canonical_hash
from .foundation_cache import RawImages, collate_images
from .residual_cache import atomic_json
from .streetclip_gradcam import content_bounds, project_cam
from .streetclip_views import image_canvas, clip_views


SIZE = (672, 294)
SCALES = (.45, .65)
REGION_KEYS = ('random', 'gradcam', 'finer')
FEATURE_KEYS = (*REGION_KEYS, 'uniform_dense', 'xai_dense')


def normalize_maps(signed, valid):
    """One shared map covers all predicted candidates; no ground truth target."""
    positive = signed.clamp_min(0)*valid[:, None]
    per_class = positive/positive.flatten(2).sum(2).clamp_min(1e-12)[:, :, None, None]
    return per_class.amax(1)


def contrastive_maps(signed):
    if signed.ndim != 4 or signed.shape[1] < 2:
        raise ValueError('Need signed maps for at least two predicted candidates')
    # Subtract signed channel-weighted activations BEFORE ReLU (Finer-CAM).
    return signed-(signed.sum(1, keepdim=True)-signed)/(signed.shape[1]-1)


def valid_patch_mask(original_size, grid, size=SIZE,*,ui_masks=True,footer_fraction=0.):
    width, height = original_size
    gh, gw = grid
    left, top, right, bottom = content_bounds(original_size, size)
    px = (np.arange(gw)+.5)*size[0]/gw
    py = (np.arange(gh)+.5)*size[1]/gh
    xx, yy = np.meshgrid((px-left)/(right-left), (py-top)/(bottom-top))
    valid = (xx >= 0)&(xx < 1)&(yy >= 0)&(yy < 1)
    boxes=(WIDE_UI if width/height >= 1.8 else NARROW_UI) if ui_masks else ()
    for x0, y0, x1, y1 in boxes:
        valid &= ~((xx >= x0)&(xx < x1)&(yy >= y0)&(yy < y1))
    if not 0<=footer_fraction<1:raise ValueError('Invalid redacted footer fraction')
    if footer_fraction:valid &= yy < 1-footer_fraction
    if not valid.any():
        raise ValueError('No scene patches remain after content/UI masking')
    return valid


def candidate_maps(model, head, pixels, candidates, original_sizes,*,ui_masks=True,footer_fraction=0.):
    """One unchanged forward, five last-block backward passes; frozen weights.

Detaching the target layer cuts gradient storage for earlier encoder blocks,
without changing its activation or its exact downstream activation gradient.
"""
    if torch.is_inference_mode_enabled():
        raise RuntimeError('XAI gradient computation cannot run under inference_mode')
    if any(p.requires_grad for p in model.parameters()) or any(p.requires_grad for p in head.parameters()):
        raise ValueError('Freeze the exact encoder and country head before attribution')
    gh = pixels.shape[-2]//model.config.patch_size
    gw = pixels.shape[-1]//model.config.patch_size
    if candidates.shape != (len(pixels), 5):
        raise ValueError('Expected exactly five prediction-only candidates per image')
    layer = model.vision_model.encoder.layers[-1]
    captured = {}

    def before(module, inputs):
        captured['residual'] = inputs[0].detach()

    def target(module, inputs, output):
        value = output.detach().requires_grad_(True)
        captured['activation'] = value
        return value

    hooks = [layer.layer_norm1.register_forward_pre_hook(before), layer.layer_norm1.register_forward_hook(target)]
    try:
        with torch.enable_grad(), torch.autocast(pixels.device.type, dtype=torch.float16, enabled=pixels.is_cuda):
            output = model(pixel_values=pixels, interpolate_pos_encoding=True)
        with torch.enable_grad():
            feature = F.normalize(output.image_embeds.float(), dim=1)
            logits = head(feature)
        activation = captured['activation']
        if activation.shape[1] != gh*gw+1:
            raise ValueError('Rectangular patch/CLS shape mismatch')
        signed = []
        with torch.enable_grad():
            for rank in range(5):
                value = logits.gather(1, candidates[:, rank:rank+1]).sum()
                gradient = torch.autograd.grad(value, activation, retain_graph=rank < 4)[0]
                if not torch.isfinite(gradient).all() or not torch.isfinite(logits).all():
                    raise ValueError('Non-finite attribution')
                alpha = gradient[:, 1:].float().mean(1, keepdim=True)
                signed.append((alpha*activation[:, 1:].detach().float()).sum(-1).reshape(-1, gh, gw))
        signed = torch.stack(signed, dim=1).detach()
        valid = torch.from_numpy(np.stack([valid_patch_mask(s, (gh, gw),ui_masks=ui_masks,
            footer_fraction=footer_fraction) for s in original_sizes])).to(pixels.device)
        ordinary = normalize_maps(signed, valid)
        finer = normalize_maps(contrastive_maps(signed), valid)
        # Grad-ECLIP-inspired value path: retain residual/MLP/projection, skip
        # spatial attention in this AUXILIARY dense readout only. Inference
        # logits above remain exactly those of the original unchanged encoder.
        with torch.inference_mode(), torch.autocast(pixels.device.type, dtype=torch.float16, enabled=pixels.is_cuda):
            value = layer.self_attn.out_proj(layer.self_attn.v_proj(activation.detach()))+captured['residual']
            value = value+layer.mlp(layer.layer_norm2(value))
            dense = model.visual_projection(model.vision_model.post_layernorm(value[:, 1:]))
        dense = dense.float().detach()
        uniform = valid.float()/valid.flatten(1).sum(1)[:, None, None]
        weights = finer/finer.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]
        empty = finer.flatten(1).sum(1) <= 1e-12
        weights[empty] = uniform[empty]
        uniform_feature = F.normalize((dense*uniform.flatten(1)[:, :, None]).sum(1), dim=1)
        weighted_feature = F.normalize((dense*weights.flatten(1)[:, :, None]).sum(1), dim=1)
        return {'global': feature.detach(), 'logits': logits.detach(),
                'gradcam_map': ordinary.cpu().numpy(), 'finer_map': finer.cpu().numpy(),
                'uniform_dense': uniform_feature[:, None].cpu().numpy(),
                'xai_dense': weighted_feature[:, None].cpu().numpy()}
    finally:
        for hook in hooks:
            hook.remove()


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = lambda r: (r[2]-r[0])*(r[3]-r[1])
    return intersection/max(area(a)+area(b)-intersection, 1)


def random_boxes(size, path, seed):
    """Matched budget: two .45 and two .65 crops, independently of labels."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}:{path}'.encode()).digest()[:8], 'big'))
    width, height = size
    result = []
    for fraction in SCALES:
        bw, bh = max(1, round(width*fraction)), max(1, round(height*fraction))
        for _ in range(2):
            for attempt in range(100):
                x, y = int(rng.integers(width-bw+1)), int(rng.integers(height-bh+1))
                box = (x, y, x+bw, y+bh)
                if not result or max(box_iou(box, r) for r in result) <= .7 or attempt == 99:
                    break
            result.append(box)
    return result


def select_boxes(cam, size, fallback):
    """Deterministic mean-saliency ranking with overlap penalty and two scales."""
    if not np.isfinite(cam).all():
        raise ValueError('Invalid CAM')
    if float(np.maximum(cam, 0).sum()) <= 1e-12:
        return list(fallback)
    width, height = size
    # Remove letterboxing before scoring proposals in ORIGINAL image coordinates.
    small = Image.fromarray(cam.astype('float32')).resize(SIZE, Image.Resampling.BILINEAR)
    small = np.asarray(small.crop(content_bounds(size, SIZE)).resize((96, 48), Image.Resampling.BILINEAR))
    result = []
    for fraction in SCALES:
        bw, bh = max(1, round(width*fraction)), max(1, round(height*fraction))
        proposals = [(round(x), round(y), round(x)+bw, round(y)+bh)
                     for y in np.linspace(0, height-bh, 5) for x in np.linspace(0, width-bw, 7)]
        for _ in range(2):
            def score(box):
                x0, y0, x1, y1 = box
                region = small[int(y0*48/height):max(int(y0*48/height)+1, int(y1*48/height)),
                               int(x0*96/width):max(int(x0*96/width)+1, int(x1*96/width))]
                overlap = max((box_iou(box, r) for r in result), default=0.)
                return float(region.mean())*(1-.8*overlap), -y0, -x0
            available = [r for r in proposals if r not in result]
            result.append(max(available, key=score))
    return result


def encode_region_batch(images, paths, candidates, model, processor, head, device, seed):
    masked = [mask_interface(image) for image in images]
    fill = tuple(round(255*v) for v in processor.image_mean)
    canvases = [image_canvas(image, *SIZE, fill) for image in masked]
    pixels = processor(images=canvases, return_tensors='pt', do_resize=False, do_center_crop=False)['pixel_values'].to(device)
    evidence = candidate_maps(model, head, pixels, candidates, [image.size for image in images])
    boxes = []
    families = {key: [] for key in REGION_KEYS}
    for i, (image, path) in enumerate(zip(masked, paths)):
        random = random_boxes(image.size, path, seed)
        choices = {'random': random, **{key: select_boxes(evidence[key+'_map'][i], image.size, random)
                                       for key in ('gradcam', 'finer')}}
        boxes.append([choices[key] for key in REGION_KEYS])
        for key in REGION_KEYS:
            families[key].extend(image.crop(box) for box in choices[key])
    result = {'boxes': np.asarray(boxes, dtype=np.int32),
              'maps': np.stack((evidence['gradcam_map'], evidence['finer_map']), axis=1).astype('float16')}
    for key in REGION_KEYS:
        # UI was masked ONCE in the original frame; never mask a local crop again.
        values = torch.cat([clip_views(families[key][i:i+16], model, processor, device, 336)
                            for i in range(0, len(families[key]), 16)])
        result[key] = values.cpu().numpy().reshape(len(images), 4, -1)
    result.update({key: evidence[key].astype('float32') for key in ('uniform_dense', 'xai_dense')})
    result['global'] = evidence['global'].cpu().numpy()
    return result


def build_cache(directory, rows, root, model, processor, head, device, spec, old_global,
                *, batch_size=4, workers=4):
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = canonical_hash(spec)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json') != spec:
        raise ValueError('XAI cache specification changed')
    atomic_json(directory/'spec.json', spec)
    marker = directory/'complete.json'
    if marker.exists():
        meta = load_json(marker)
        if meta['fingerprint'] != fingerprint or meta['images'] != len(rows):
            raise ValueError('XAI cache provenance differs')
        for name, sha in meta['sha256'].items():
            if file_sha256(directory/name) != sha:
                raise ValueError('XAI cache bytes changed')
        return meta
    progress = load_json(directory/'progress.json') if (directory/'progress.json').exists() else {'completed': 0, 'fingerprint': fingerprint}
    if progress['fingerprint'] != fingerprint or not 0 <= progress['completed'] <= len(rows):
        raise ValueError('Invalid XAI cache resume marker')
    done = progress['completed']
    arrays = {key: np.load(directory/(key+'.npy'), mmap_mode='r+') for key in
              (*FEATURE_KEYS, 'boxes', 'maps') if (directory/(key+'.npy')).exists()}
    if done and set(arrays) != set((*FEATURE_KEYS, 'boxes', 'maps')):
        raise ValueError('Committed XAI cache is missing an array')
    if old_global.shape[0] != len(rows):
        raise ValueError('Original global cache row count changed')
    loader = DataLoader(Subset(RawImages(root, rows), range(done, len(rows))), batch_size=batch_size,
                        shuffle=False, num_workers=workers, collate_fn=collate_images)
    print(json.dumps({'stage': 'xai_cache', 'seed': spec['seed'], 'resumed': done, 'total': len(rows)}), flush=True)
    for step, (images, ids) in enumerate(loader):
        if ids != list(range(done, done+len(images))):
            raise ValueError('XAI image order changed')
        gx = torch.from_numpy(old_global[ids].copy()).to(device)
        with torch.no_grad():
            expected = head(gx)
            candidates = expected.topk(5, dim=1).indices
        values = encode_region_batch(images, [rows[i]['relative_path'] for i in ids], candidates,
                                     model, processor, head, device, spec['seed'])
        fresh = torch.from_numpy(values.pop('global')).to(device)
        with torch.no_grad():
            discrepancy = float((head(fresh)-expected).abs().max())
        if discrepancy > .03 or not torch.all((fresh*gx).sum(1) > .999):
            raise ValueError(f'Attribution forward no longer matches the original global encoder: {discrepancy}')
        n = len(images)
        for key, value in values.items():
            if not np.isfinite(value).all() or len(value) != n:
                raise ValueError('Non-finite/incomplete XAI feature batch')
            if key in FEATURE_KEYS and not np.allclose(np.linalg.norm(value, axis=-1), 1., atol=.001):
                raise ValueError('XAI region/dense features must have unit norm')
            if key not in arrays:
                arrays[key] = np.lib.format.open_memmap(directory/(key+'.npy'), mode='w+',
                    dtype=value.dtype, shape=(len(rows), *value.shape[1:]))
            if arrays[key].shape != (len(rows), *value.shape[1:]):
                raise ValueError('XAI cache array shape changed')
            arrays[key][done:done+n] = value
            arrays[key].flush()
        done += n
        atomic_json(directory/'progress.json', {'completed': done, 'fingerprint': fingerprint})
        if step == 0 or (step+1) % 100 == 0 or done == len(rows):
            print(json.dumps({'stage': 'xai_cache', 'seed': spec['seed'], 'completed': done,
                              'total': len(rows), 'max_logit_difference_this_batch': discrepancy}), flush=True)
    if done != len(rows) or not arrays:
        raise ValueError('XAI feature extraction incomplete')
    atomic_json(directory/'paths.json', [r['relative_path'] for r in rows])
    meta = {'spec': spec, 'fingerprint': fingerprint, 'images': done, 'dimension': old_global.shape[1],
            'sha256': {key+'.npy': file_sha256(directory/(key+'.npy')) for key in arrays}}
    meta['sha256']['paths.json'] = file_sha256(directory/'paths.json')
    atomic_json(marker, meta)
    return meta
