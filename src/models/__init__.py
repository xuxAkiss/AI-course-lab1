"""Unified model registry."""

import torch.nn as nn

from .custom_cnn import BaselineCNN, CIFARResNet
from .pretrained import build_pretrained_model


PRETRAINED_ARCHS = {
    "resnet18_pretrained",
    "mobilenet_v2_pretrained",
    "vit_b_16_pretrained",
}


def build_model(
    model_name: str, num_classes: int = 10, pretrained: bool = True
) -> nn.Module:
    """Instantiate a model by name."""
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if model_name == "cifar_resnet18":
        return CIFARResNet(num_blocks=(2, 2, 2, 2), num_classes=num_classes, use_se=False)
    if model_name == "cifar_resnet18_se":
        return CIFARResNet(num_blocks=(2, 2, 2, 2), num_classes=num_classes, use_se=True)
    if model_name in PRETRAINED_ARCHS:
        return build_pretrained_model(model_name, num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model_name: {model_name}")
