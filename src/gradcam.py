"""Self-contained Grad-CAM implementation using PyTorch forward/backward hooks."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute Grad-CAM heatmaps for a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(
        self, x: torch.Tensor, class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Generate normalized [0, 1] Grad-CAM heatmap for a single image (1, C, H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Select the last spatial convolutional block for Grad-CAM."""
    if model_name == "baseline_cnn":
        return model.features[-1]
    if model_name in {"cifar_resnet18", "cifar_resnet18_se", "resnet18_pretrained"}:
        return model.layer4[-1]
    if model_name == "mobilenet_v2_pretrained":
        return model.features[-1]
    raise ValueError(f"Grad-CAM target layer not defined for {model_name}")
