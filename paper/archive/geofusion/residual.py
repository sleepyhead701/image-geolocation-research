"""Frozen country baseline with quality-gated residual sign and road logits."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from geobaseline.model import build_model
from geobaseline.preprocessing import PREPROCESSING_VERSION
from .road import ROAD_DIM

RESIDUAL_VERSION = 2
BASELINE_MANIFEST = '9cbd8b70e8522b5aa4a20fba4fa7b2ecea855cf377f98e41ebb162a07f8a8040'
BASELINE_VAL_F1 = 0.3616857510195292
BASELINE_TEST_TOP1 = 0.6270327912556651
BASELINE_TEST_F1 = 0.3307345320949637


def state_signature(state):
    """Hash values and metadata, independently of torch.save ZIP serialization."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}|'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_country_baseline(path, labels, summary):
    checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
    if checkpoint.get('smoke_run', True) or checkpoint.get('smoke_checkpoint', False):
        raise ValueError('A smoke checkpoint cannot initialize the country baseline')
    if (checkpoint.get('labels') != labels or checkpoint.get('manifest_sha256') != summary['manifest_sha256']
            or summary['manifest_sha256'] != BASELINE_MANIFEST):
        raise ValueError('Baseline label mapping or fixed split differs from the 62.7% experiment')
    if (checkpoint.get('epoch') != 13 or abs(checkpoint.get('best_score', -1)-BASELINE_VAL_F1) > 1e-12
            or checkpoint.get('preprocessing_version') != PREPROCESSING_VERSION):
        raise ValueError('Expected the genuine epoch-14 best country checkpoint')
    config = checkpoint['config']
    if (config.get('architecture') != 'efficientnet_b0' or not config.get('mask_ui')
            or (config.get('width'), config.get('height')) != (512, 256)):
        raise ValueError('Baseline architecture or preprocessing differs')
    model = build_model(len(labels), pretrained=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.requires_grad_(False).eval()
    return checkpoint, state_signature(model.state_dict())


class ResidualGeoFusion(nn.Module):
    """The original EfficientNet AND classifier remain frozen and in eval mode.

    All variants instantiate identical modules in the same order so seeds give
    matched initial weights. Unused modules are frozen and never executed.
    """
    def __init__(self, baseline_state, num_classes, use_signs=True, use_road=True,
                 gate_mode='adaptive', pretrained_crop=True, gate_bias=-1.5,
                 max_delta=2., branch_dropout=.1):
        super().__init__()
        if gate_mode not in ('adaptive', 'fixed'):
            raise ValueError('gate_mode must be adaptive or fixed')
        self.use_signs, self.use_road, self.gate_mode = use_signs, use_road, gate_mode
        self.gate_bias, self.max_delta, self.branch_dropout = gate_bias, max_delta, branch_dropout
        self.fixed_gate = 1./(1.+math.exp(-gate_bias))
        self.baseline = build_model(num_classes, pretrained=False)
        self.baseline.load_state_dict(baseline_state, strict=True)
        self.baseline.requires_grad_(False).eval()
        self.baseline_signature = state_signature(self.baseline.state_dict())
        self.crop = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained_crop else None).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.context = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 64), nn.ReLU())
        self.sign_norm = nn.LayerNorm(576)
        self.sign_attention = nn.Sequential(nn.Linear(580, 64), nn.ReLU(), nn.Linear(64, 1))
        self.sign_delta = nn.Sequential(nn.Linear(576, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, num_classes))
        self.road_delta = nn.Sequential(nn.Linear(ROAD_DIM, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, num_classes))
        # Context is only used by the gates, never replaces the baseline head.
        self.sign_gate = nn.Sequential(nn.Linear(64+5+3, 32), nn.ReLU(), nn.Linear(32, 1))
        self.road_gate = nn.Sequential(nn.Linear(64+8+3, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer('road_mean', torch.zeros(ROAD_DIM))
        self.register_buffer('road_std', torch.ones(ROAD_DIM))
        for head in (self.sign_delta, self.road_delta):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.sign_attention[-1].weight)
        nn.init.zeros_(self.sign_attention[-1].bias)
        for gate in (self.sign_gate, self.road_gate):
            nn.init.zeros_(gate[-1].weight)
            nn.init.constant_(gate[-1].bias, gate_bias)
        self.set_phase(True)

    def set_phase(self, head_only):
        self.baseline.requires_grad_(False)
        self.crop.requires_grad_(self.use_signs and not head_only)
        for module in (self.sign_norm, self.sign_attention, self.sign_delta):
            module.requires_grad_(self.use_signs)
        self.road_delta.requires_grad_(self.use_road)
        self.context.requires_grad_(self.gate_mode == 'adaptive' and (self.use_signs or self.use_road))
        self.sign_gate.requires_grad_(self.gate_mode == 'adaptive' and self.use_signs)
        self.road_gate.requires_grad_(self.gate_mode == 'adaptive' and self.use_road)

    def train(self, mode=True):
        super().train(mode)
        self.baseline.eval()
        for layer in self.crop.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        if not any(p.requires_grad for p in self.crop.parameters()):
            self.crop.eval()
        return self

    @torch.no_grad()
    def encode_scene(self, scene):
        self.baseline.eval()
        g = self.baseline.avgpool(self.baseline.features(scene)).flatten(1)
        return g, self.baseline.classifier(g)

    def assert_baseline_unchanged(self):
        if state_signature(self.baseline.state_dict()) != self.baseline_signature:
            raise RuntimeError('Frozen baseline parameters or buffers changed')

    def forward(self, scene, crops, crop_mask, road, scores, quality, return_details=False):
        g, base = self.encode_scene(scene)
        return self.forward_cached(g, base, crops, crop_mask, road, scores, quality, return_details)

    def forward_cached(self, scene_features, base_logits, crops, crop_mask, road, scores, quality,
                       return_details=False):
        batch, count = crop_mask.shape
        base_logits = base_logits.float()
        probabilities = base_logits.softmax(1)
        top2 = probabilities.topk(2, dim=1).values
        uncertainty = torch.stack([top2[:, 0], top2[:, 0]-top2[:, 1],
            -(probabilities*probabilities.clamp_min(1e-8).log()).sum(1)/math.log(base_logits.shape[1])], 1)
        context = self.context(scene_features.float()) if self.gate_mode == 'adaptive' else None
        output = base_logits
        details = {}
        if self.use_signs:
            mask = crop_mask.bool()
            vectors = torch.zeros((batch*count, 576), device=crops.device, dtype=scene_features.dtype)
            # Run only real crops; missing crops cannot alter BN statistics or
            # waste B*K convolution passes. BN running statistics are fixed.
            flat_mask = mask.flatten()
            if flat_mask.any():
                encoded = self.pool(self.crop(crops.flatten(0, 1)[flat_mask])).flatten(1)
                vectors = vectors.to(encoded.dtype).index_copy(0, flat_mask.nonzero().flatten(), encoded)
            vectors = self.sign_norm(vectors.reshape(batch, count, 576))
            q = quality.to(vectors.dtype)
            attention = self.sign_attention(torch.cat([vectors, q], -1)).squeeze(-1)
            prior = (q[..., 0]*q[..., 1].clamp_min(.05)).clamp_min(1e-6)
            attention = (attention+prior.log()).masked_fill(~mask, -1e4)
            weights = attention.float().softmax(1)*mask
            weights = weights/weights.sum(1, keepdim=True).clamp_min(1e-8)
            pooled = (vectors*weights[..., None]).sum(1)
            n = mask.sum(1, keepdim=True).to(pooled.dtype)
            present = (n > 0).to(pooled.dtype)
            mean_q = (q*mask[..., None]).sum(1)/n.clamp_min(1)
            info = torch.cat([n/count, mean_q[:, :2], mean_q[:, 3:4],
                              (scores*mask).max(1, keepdim=True).values], 1)
            gate = (self.sign_gate(torch.cat([context, info, uncertainty], 1)).float().sigmoid()
                    if self.gate_mode == 'adaptive' else torch.full_like(present, self.fixed_gate))
            raw = self.sign_delta(pooled)
            delta = self.max_delta*torch.tanh(raw.float()/self.max_delta)
            active = present
            if self.training and self.branch_dropout:
                active = active*(torch.rand_like(active) >= self.branch_dropout)
            correction = active*gate*delta
            output = output+correction
            details.update(sign_gate=(gate*present).float(), sign_present=present.float(),
                           sign_correction=correction.float())
        if self.use_road:
            present = (road[:, -2:-1] > 0).to(road.dtype)
            z = ((road-self.road_mean)/self.road_std).clamp(-10, 10)
            # Color/edge density, line support, orientation and visible ROI.
            info = road[:, [0, 1, 2, 20, 21, 24, 25, 28]]
            gate = (self.road_gate(torch.cat([context, info, uncertainty], 1)).float().sigmoid()
                    if self.gate_mode == 'adaptive' else torch.full_like(present, self.fixed_gate))
            raw = self.road_delta(z)
            delta = self.max_delta*torch.tanh(raw.float()/self.max_delta)
            active = present
            if self.training and self.branch_dropout:
                active = active*(torch.rand_like(active) >= self.branch_dropout)
            correction = active*gate*delta
            output = output+correction
            details.update(road_gate=(gate*present).float(), road_present=present.float(),
                           road_correction=correction.float())
        return (output, details) if return_details else output
