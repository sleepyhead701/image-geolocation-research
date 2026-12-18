"""Train-only, abstaining semantic pseudo-labels and a shared-feature auxiliary head.

These are weak labels from a frozen independent vision-language teacher, not
human-verified geographic explanations. Country names never enter teacher prompts.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cache import canonical_hash


def validate_bank(bank):
    if bank.get('version') != 1 or not bank.get('groups'):
        raise ValueError('Unsupported or empty cue bank')
    group_ids, cue_ids = [], []
    for group in bank['groups']:
        group_ids.append(group['id'])
        choices = group['choices']
        if len(choices) < 3 or sum(bool(x.get('abstain')) for x in choices) != 1:
            raise ValueError('Each group needs >=2 cues and one explicit unknown choice')
        for choice in choices:
            if not choice.get('prompts') or not all(isinstance(p, str) and p.strip() for p in choice['prompts']):
                raise ValueError('Every choice needs visual text prompts')
            if not choice.get('abstain'):
                cue_ids.append(choice['id'])
    if len(set(group_ids)) != len(group_ids) or len(set(cue_ids)) != len(cue_ids):
        raise ValueError('Repeated group or cue ID')
    if not 20 <= len(cue_ids) <= 40:
        raise ValueError('Pilot requires 20-40 declared visual cues')
    return cue_ids


def probabilities_to_labels(probabilities, bank, *, confidence=.70, margin=.20):
    """Accept only confident observable groups; unknown is never a negative label."""
    cue_ids = validate_bank(bank)
    if not .5 < confidence < 1 or not 0 < margin < 1:
        raise ValueError('Invalid confidence/margin thresholds')
    targets, masks, strengths = [], [], []
    samples = None
    for group in bank['groups']:
        p = np.asarray(probabilities[group['id']], dtype=np.float32)
        if (p.ndim != 2 or p.shape[1] != len(group['choices']) or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-4)):
            raise ValueError('Invalid teacher probabilities')
        if samples is not None and len(p) != samples:
            raise ValueError('Teacher groups have different image counts')
        samples = len(p)
        order = np.argsort(-p, axis=1, kind='stable')
        top = order[:, 0]
        strength = p[np.arange(samples), top]
        gap = strength - p[np.arange(samples), order[:, 1]]
        observable = np.array([not choice.get('abstain', False) for choice in group['choices']])
        accepted = (strength >= confidence) & (gap >= margin) & observable[top]
        for j, choice in enumerate(group['choices']):
            if choice.get('abstain'):
                continue
            targets.append((top == j).astype(np.float32))
            masks.append(accepted)
        strengths.append(np.where(accepted, strength, 0))
    return {'cue_ids': cue_ids, 'targets': np.stack(targets, 1),
            'mask': np.stack(masks, 1), 'group_strength': np.stack(strengths, 1)}


def prune_unsupported(labels, *, minimum_positive=32, minimum_negative=32):
    if minimum_positive < 1 or minimum_negative < 1:
        raise ValueError('Support thresholds must be positive')
    targets = np.asarray(labels['targets'])
    mask = np.array(labels['mask'], dtype=bool, copy=True)
    positive = ((targets == 1) & mask).sum(0)
    negative = ((targets == 0) & mask).sum(0)
    enabled = (positive >= minimum_positive) & (negative >= minimum_negative)
    mask[:, ~enabled] = False
    return dict(labels, mask=mask, enabled=enabled, positive=positive, negative=negative)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        with np.load(temporary, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays):
                raise ValueError('Incomplete pseudo-label archive')
            for key, value in arrays.items():
                if not np.array_equal(saved[key], np.asarray(value)):
                    raise ValueError('Pseudo-label write/readback mismatch')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_label_arrays(paths, targets, mask, train_rows, cue_ids):
    expected = [r['relative_path'] for r in train_rows]
    if any(r['split'] != 'train' for r in train_rows) or list(paths) != expected or len(set(paths)) != len(paths):
        raise ValueError('Pseudo-labels must match the exact train-only manifest order')
    if targets.shape != mask.shape or targets.shape != (len(paths), len(cue_ids)):
        raise ValueError('Unexpected pseudo-label dimensions')
    if not np.isfinite(targets).all() or not np.isin(targets, [0, 1]).all() or mask.dtype != np.bool_:
        raise ValueError('Require hard pseudo-labels and an explicit boolean missing-label mask')


class CueSupervision(nn.Module):
    def __init__(self, dimension, targets, mask, *, seed, weight, provenance):
        super().__init__()
        targets = torch.as_tensor(targets, dtype=torch.float32)
        mask = torch.as_tensor(mask, dtype=torch.bool)
        if targets.ndim != 2 or targets.shape != mask.shape or not targets.shape[1] or weight < 0:
            raise ValueError('Invalid auxiliary-head configuration')
        # Initializing this head must not change the baseline LoRA or epoch RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 73421)
            self.head = nn.Linear(dimension, targets.shape[1], device='cpu')
        self.register_buffer('targets', targets, persistent=False)
        self.register_buffer('known', mask, persistent=False)
        self.weight = float(weight)
        self._spec = {'version': 1, 'weight': self.weight, 'dimension': dimension,
                      'cues': targets.shape[1], 'loss': 'masked_multilabel_BCE',
                      'head_initialization_seed': seed + 73421, 'provenance': provenance}

    def specification(self):
        return self._spec

    def loss(self, features, indices):
        # No detach: this task must update the shared vision LoRA as well.
        logits = self.head(features)
        targets, known = self.targets[indices], self.known[indices]
        elements = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        per_image = (elements * known).sum(1) / known.sum(1).clamp_min(1)
        return per_image.mean()


def label_fingerprint(bank, teacher, manifest, config):
    return canonical_hash({'bank': bank, 'teacher': teacher, 'manifest_sha256': manifest,
                           'config': config, 'image_scope': 'train_only_masked_UI',
                           'country_names_in_teacher_input': False})
