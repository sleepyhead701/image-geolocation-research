from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (efficientnet_b0, EfficientNet_B0_Weights,
                                mobilenet_v3_small, MobileNet_V3_Small_Weights)

from .road import ROAD_DIM


class GeoFusion(nn.Module):
    """YOLO is frozen/offline; both image encoders and fusion train on country labels."""
    def __init__(self, num_classes, pretrained=True, use_signs=True, use_road=True):
        super().__init__()
        self.use_signs, self.use_road = use_signs, use_road
        self.scene = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None).features
        self.crop = (mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features
                     if use_signs else None)
        self.road_mlp = (nn.Sequential(nn.Linear(ROAD_DIM, 64), nn.ReLU(), nn.Dropout(.1))
                         if use_road else None)
        self.register_buffer("road_mean", torch.zeros(ROAD_DIM))
        self.register_buffer("road_std", torch.ones(ROAD_DIM))
        self.scene_norm = nn.LayerNorm(1280)
        self.sign_norm = nn.LayerNorm(576) if use_signs else None
        size = 1280 + (576 + 3 if use_signs else 0) + (64 + 1 if use_road else 0)
        self.head = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Dropout(.4),
                                  nn.Linear(256, num_classes))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def set_phase(self, head_only):
        self.scene.requires_grad_(not head_only)
        if self.crop is not None:
            self.crop.requires_grad_(not head_only)

    def train(self, mode=True):
        super().train(mode)
        # Tiny and sometimes empty crop batches need fixed ImageNet BN statistics.
        for encoder in (self.scene, self.crop):
            if encoder is not None:
                for layer in encoder.modules():
                    if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                        layer.eval()
                if not any(p.requires_grad for p in encoder.parameters()):
                    encoder.eval()
        return self

    def forward(self, scene, crops, crop_mask, road, scores):
        g = self.scene_norm(self.pool(self.scene(scene)).flatten(1))
        parts = [g]
        if self.use_signs:
            batch, count = crop_mask.shape
            # Fixed B*K forward also works for a batch with no valid crops.
            vectors = self.pool(self.crop(crops.flatten(0, 1))).flatten(1).reshape(batch, count, 576)
            mask = crop_mask.to(vectors.dtype)
            n = mask.sum(1, keepdim=True)
            s = (vectors * mask[..., None]).sum(1) / n.clamp_min(1)
            present = (n > 0).to(s.dtype)
            s = self.sign_norm(s) * present  # LayerNorm bias must not create a missing sign.
            info = torch.cat([present, n / count, (scores * mask).sum(1, keepdim=True) / n.clamp_min(1)], 1)
            parts.extend([s, info])
        if self.use_road:
            valid = road[:, -2:-1]
            z = ((road - self.road_mean) / self.road_std).clamp(-10, 10)
            parts.extend([self.road_mlp(z) * valid, valid])
        return self.head(torch.cat(parts, dim=1))
