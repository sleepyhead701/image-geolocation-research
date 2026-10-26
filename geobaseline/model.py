from __future__ import annotations

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(num_classes, pretrained=True, architecture="efficientnet_b0"):
    if architecture != "efficientnet_b0":
        raise ValueError("This baseline implements efficientnet_b0 only.")
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def set_phase(model, head_only):
    model.features.requires_grad_(not head_only)
    model.classifier.requires_grad_(True)


def set_training_mode(model, head_only, freeze_batchnorm):
    model.train()
    if head_only:
        model.features.eval()
    elif freeze_batchnorm:
        for module in model.features.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
