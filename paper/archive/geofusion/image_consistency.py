"""Geometry-preserving perturbations and symmetric prediction consistency."""
import hashlib
import io
import random

from PIL import Image, ImageEnhance
import torch
from torch.nn import functional as F

DEFAULT = {'weight': .1, 'temperature': 1., 'ramp_epochs': 1.,
           'brightness': [.85, 1.15], 'contrast': [.85, 1.15], 'jpeg_quality': [75, 95],
           'geometric_transform': 'none', 'version': 'photometric-consistency-v1'}


def perturb(image, relative_path, seed, epoch, config):
    key = f'{seed}|{epoch}|{relative_path}|{config["version"]}'.encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))
    value = ImageEnhance.Brightness(image).enhance(rng.uniform(*config['brightness']))
    value = ImageEnhance.Contrast(value).enhance(rng.uniform(*config['contrast']))
    stream = io.BytesIO()
    value.save(stream, format='JPEG', quality=rng.randint(*config['jpeg_quality']))
    with Image.open(io.BytesIO(stream.getvalue())) as encoded:
        return encoded.convert('RGB')


def symmetric_kl(clean_logits, perturbed_logits, temperature=1.):
    if temperature <= 0 or clean_logits.shape != perturbed_logits.shape:
        raise ValueError('Matching logits and positive temperature are required')
    a = F.log_softmax(clean_logits.float() / temperature, dim=-1)
    b = F.log_softmax(perturbed_logits.float() / temperature, dim=-1)
    # Both views receive gradients. There is no teacher or distillation target.
    return .5 * ((a.exp() * (a - b)).sum(-1) + (b.exp() * (b - a)).sum(-1)).mean() * temperature**2


def ramp_weight(config, epoch, offset, train_samples):
    if config['weight'] < 0 or config['ramp_epochs'] <= 0:
        raise ValueError('Invalid consistency coefficient or ramp')
    return config['weight'] * min(1., ((epoch - 1) + offset / train_samples) / config['ramp_epochs'])
