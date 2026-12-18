"""Frozen StreetCLIP resolution and global/local feature controls."""
from __future__ import annotations

from PIL import Image
import torch
from torch.nn import functional as F

from geobaseline.preprocessing import mask_interface
from .foundation_backbones import encode


NATIVE_SIZE = 336
HIGH_SIZE = 504


def image_canvas(image, width, height, fill):
    ratio = min(width / image.width, height / image.height)
    resized = image.resize(tuple(max(1, round(n * ratio)) for n in image.size), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (width, height), fill)
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas


def overlapping_tiles(image):
    """Four deterministic quadrants with a 30% overlap in each axis."""
    w, h = image.size
    return [image.crop((round(x * w), round(y * h), round((x + .65) * w), round((y + .65) * h)))
            for y in (0., .35) for x in (0., .35)]


def clip_views(images, model, processor, device, size):
    width, height = (size, size) if isinstance(size, int) else size
    fill = tuple(round(255 * x) for x in processor.image_mean)
    canvases = [image_canvas(image, width, height, fill) for image in images]
    inputs = processor(images=canvases, return_tensors='pt', do_resize=False, do_center_crop=False)
    pixels = inputs['pixel_values'].to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        features = model(pixel_values=pixels, interpolate_pos_encoding=(width, height) != (NATIVE_SIZE, NATIVE_SIZE)).image_embeds
    features = F.normalize(features.float(), dim=1)
    if not torch.isfinite(features).all():
        raise ValueError('Invalid StreetCLIP embedding')
    return features


def encode_high_resolution(key, images, model, processor, device):
    return clip_views([mask_interface(im) for im in images], model, processor, device, HIGH_SIZE)


def encode_e2_tiles(images, model, processor, device):
    # Mask UI in the original frame before cropping, without masking the local views again.
    tiles = [tile for image in images for tile in overlapping_tiles(mask_interface(image))]
    local_features = torch.cat([clip_views(tiles[i:i + 16], model, processor, device, NATIVE_SIZE)
                                for i in range(0, len(tiles), 16)])
    return local_features.reshape(len(images), 4, -1)


def encode_global_local(key, images, model, processor, device):
    global_features = encode(key, images, model, processor, device)
    pooled = F.normalize(encode_e2_tiles(images, model, processor, device).mean(dim=1), dim=1)
    return F.normalize(torch.cat((global_features, pooled), dim=1), dim=1)
