"""Pretrained ImageNet backbones adapted for CIFAR-10 fine-tuning."""

import torch.nn as nn
from torchvision import models


def build_pretrained_model(
    arch: str, num_classes: int = 10, pretrained: bool = True
) -> nn.Module:
    """Load an ImageNet-pretrained model and replace its classification head."""
    if arch == "resnet18_pretrained":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if arch == "mobilenet_v2_pretrained":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if arch == "vit_b_16_pretrained":
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported pretrained architecture: {arch}")
