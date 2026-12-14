"""Uniform readout from the value path of the final StreetCLIP transformer block."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from geobaseline.io import file_sha256, load_json
from geobaseline.preprocessing import WIDE_UI, NARROW_UI, mask_interface
from .cache import canonical_hash
from .residual_cache import atomic_json
from .foundation_cache import RawImages, collate_images
from .streetclip_views import image_canvas

SIZE = (672, 294)


def content_bounds(original_size, canvas_size):
    width, height = original_size
    if min(original_size) <= 0:
        raise ValueError("Invalid image size")
    cw, ch = canvas_size
    ratio = min(cw / width, ch / height)
    rw, rh = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (cw - rw) // 2, (ch - rh) // 2
    return left, top, left + rw, top + rh


def valid_patch_mask(original_size, grid, size=SIZE):
    width, height = original_size
    gh, gw = grid
    left, top, right, bottom = content_bounds(original_size, size)
    px = (np.arange(gw) + 0.5) * size[0] / gw
    py = (np.arange(gh) + 0.5) * size[1] / gh
    xx, yy = np.meshgrid((px - left) / (right - left), (py - top) / (bottom - top))
    valid = (xx >= 0) & (xx < 1) & (yy >= 0) & (yy < 1)
    boxes = WIDE_UI if width / height >= 1.8 else NARROW_UI
    for x0, y0, x1, y1 in boxes:
        valid &= ~((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1))
    if not valid.any():
        raise ValueError("No scene patches remain after content/UI masking")
    return valid


def dense_readout(model, pixels, original_sizes):
    """Use the same global forward pass for both the CLS embedding and dense features."""
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the merged encoder before dense extraction")
    layer = model.vision_model.encoder.layers[-1]
    captured = {}

    def before(module, inputs):
        captured["residual"] = inputs[0].detach()

    def target(module, inputs, output):
        captured["activation"] = output.detach()

    hooks = [
        layer.layer_norm1.register_forward_pre_hook(before),
        layer.layer_norm1.register_forward_hook(target),
    ]
    try:
        with (
            torch.inference_mode(),
            torch.autocast(pixels.device.type, dtype=torch.float16, enabled=pixels.is_cuda),
        ):
            output = model(pixel_values=pixels, interpolate_pos_encoding=True)
            value = (
                layer.self_attn.out_proj(layer.self_attn.v_proj(captured["activation"]))
                + captured["residual"]
            )
            value = value + layer.mlp(layer.layer_norm2(value))
            dense = model.visual_projection(model.vision_model.post_layernorm(value[:, 1:]))
        grid = (
            pixels.shape[-2] // model.config.patch_size,
            pixels.shape[-1] // model.config.patch_size,
        )
        valid = torch.from_numpy(np.stack([valid_patch_mask(s, grid) for s in original_sizes])).to(
            pixels.device
        )
        weights = valid.float() / valid.flatten(1).sum(1)[:, None, None]
        result = F.normalize((dense.float() * weights.flatten(1)[:, :, None]).sum(1), dim=1)
        return {
            "global": F.normalize(output.image_embeds.float(), dim=1).cpu().numpy(),
            "dense": result[:, None].cpu().numpy(),
        }
    finally:
        for hook in hooks:
            hook.remove()


def encode_batch(images, model, processor, device):
    fill = tuple(round(255 * v) for v in processor.image_mean)
    canvases = [image_canvas(mask_interface(image), *SIZE, fill) for image in images]
    pixels = processor(images=canvases, return_tensors="pt", do_resize=False, do_center_crop=False)[
        "pixel_values"
    ].to(device)
    return dense_readout(model, pixels, [image.size for image in images])


def build_cache(
    directory,
    rows,
    image_root,
    model,
    processor,
    head,
    device,
    spec,
    old_global,
    *,
    batch_size=4,
    workers=4,
):
    """A single split cache; label fields are not passed to the image extractor."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    image_rows = [{k: r[k] for k in ("relative_path", "sha256")} for r in rows]
    fingerprint = canonical_hash(spec)
    if (directory / "spec.json").exists() and load_json(directory / "spec.json") != spec:
        raise ValueError("Dense cache specification changed")
    atomic_json(directory / "spec.json", spec)
    marker = directory / "complete.json"
    if marker.exists():
        meta = load_json(marker)
        if meta["fingerprint"] != fingerprint or meta["images"] != len(rows):
            raise ValueError("Dense cache provenance changed")
        for name, wanted in meta["sha256"].items():
            if file_sha256(directory / name) != wanted:
                raise ValueError("Dense cache checksum changed")
        return meta
    progress = (
        load_json(directory / "progress.json")
        if (directory / "progress.json").exists()
        else {"completed": 0, "fingerprint": fingerprint}
    )
    done = progress["completed"]
    if progress["fingerprint"] != fingerprint or not 0 <= done <= len(rows):
        raise ValueError("Invalid dense resume marker")
    if old_global.shape[0] != len(rows):
        raise ValueError("Original global cache row count changed")
    shape = (len(rows), 1, old_global.shape[1])
    array_path = directory / "dense.npy"
    if array_path.exists():
        array = np.load(array_path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError("Dense cache array schema changed")
    else:
        if done:
            raise ValueError("Committed dense cache is missing")
        temporary = directory / "dense.npy.initializing"
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype="float32", shape=shape)
        array.flush()
        del array
        temporary.replace(array_path)
        array = np.load(array_path, mmap_mode="r+")
    loader = DataLoader(
        Subset(RawImages(image_root, image_rows), range(done, len(rows))),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_images,
    )
    for step, (images, ids) in enumerate(loader):
        if ids != list(range(done, done + len(images))):
            raise ValueError("Dense image order changed")
        gx = torch.from_numpy(old_global[ids].copy()).to(device)
        with torch.no_grad():
            expected = head(gx)
            candidates = expected.topk(5, dim=1).indices
        values = encode_batch(images, model, processor, device)
        fresh = torch.from_numpy(values["global"]).to(device)
        with torch.no_grad():
            difference = float((head(fresh) - expected).abs().max())
        if difference > 0.03 or not bool(torch.all((fresh * gx).sum(1) > 0.999)):
            raise ValueError(f"Dense forward differs from frozen full-train encoder: {difference}")
        dense = values["dense"]
        n = len(images)
        if dense.shape != (n, 1, shape[2]) or not np.isfinite(dense).all():
            raise ValueError("Invalid dense feature batch")
        if not np.allclose(np.linalg.norm(dense, axis=-1), 1, atol=0.001):
            raise ValueError("Dense features need unit norm")
        array[done : done + n] = dense
        array.flush()
        done += n
        atomic_json(directory / "progress.json", {"completed": done, "fingerprint": fingerprint})
        if step == 0 or (step + 1) % 100 == 0 or done == len(rows):
            print(
                json.dumps(
                    {
                        "stage": "dense_cache",
                        "mode": spec["mode"],
                        "seed": spec["seed"],
                        "split": spec["split"],
                        "completed": done,
                        "total": len(rows),
                        "logit_difference": difference,
                    }
                ),
                flush=True,
            )
    if done != len(rows):
        raise ValueError("Dense extraction incomplete")
    atomic_json(directory / "paths.json", [r["relative_path"] for r in image_rows])
    meta = {
        "spec": spec,
        "fingerprint": fingerprint,
        "images": done,
        "dimension": shape[2],
        "sha256": {name: file_sha256(directory / name) for name in ("dense.npy", "paths.json")},
    }
    atomic_json(marker, meta)
    return meta
