"""Loss functions tailored for imbalanced, noisy multimodal sentiment analysis."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fusion import ModelOutput


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = 3,
    mode: str = "sqrt_inv",
) -> torch.Tensor:
    """Compute class weights from training labels.

    Modes:
      - `inv`: N / (C * n_c)
      - `sqrt_inv`: sqrt(N / (C * n_c)), softer rebalancing that avoids hurting overall Acc
      - `effective`: Class-Balanced Effective Number (Cui et al., CVPR 2019, beta=0.999)
    """
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "inv":
        w = counts.sum() / (num_classes * counts)
    elif mode == "sqrt_inv":
        w = np.sqrt(counts.sum() / (num_classes * counts))
    elif mode == "effective":
        beta = 0.999
        eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
        w = 1.0 / eff
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def compute_class_priors(labels: Sequence[int], num_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(counts.sum(), 1.0)
    return torch.tensor(priors, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-6, max=1.0)
        focal_factor = (1.0 - pt) ** self.gamma
        return (focal_factor * ce).mean()


class LogitAdjustedLoss(nn.Module):
    """Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021) for long-tailed classes."""

    def __init__(
        self,
        class_priors: torch.Tensor,
        tau: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing
        self.register_buffer("logit_bias", tau * torch.log(class_priors.clamp(min=1e-12)))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.logit_bias.to(logits.dtype)
        return F.cross_entropy(adj_logits, targets, label_smoothing=self.label_smoothing)


def symmetric_kl_loss(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """R-Drop symmetric KL divergence between two stochastic forward passes."""
    p_log = F.log_softmax(logits_p, dim=-1)
    q_log = F.log_softmax(logits_q, dim=-1)
    p = p_log.exp()
    q = q_log.exp()
    kl_pq = F.kl_div(q_log, p, reduction="batchmean")
    kl_qp = F.kl_div(p_log, q, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp)


class MultimodalLoss(nn.Module):
    """Combined primary + auxiliary unimodal + optional R-Drop consistency loss."""

    def __init__(
        self,
        loss_type: str = "ce",
        label_smoothing: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
        class_priors: Optional[torch.Tensor] = None,
        focal_gamma: float = 2.0,
        logit_adj_tau: float = 0.5,
        aux_text_weight: float = 0.2,
        aux_image_weight: float = 0.2,
        rdrop_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.loss_type = loss_type
        self.aux_text_weight = aux_text_weight
        self.aux_image_weight = aux_image_weight
        self.rdrop_alpha = rdrop_alpha

        if loss_type == "ce":
            self.primary = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        elif loss_type == "weighted_ce":
            self.primary = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        elif loss_type == "focal":
            self.primary = FocalLoss(gamma=focal_gamma, weight=class_weights, label_smoothing=label_smoothing)
        elif loss_type == "logit_adj":
            if class_priors is None:
                raise ValueError("logit_adj loss requires class_priors")
            self.primary = LogitAdjustedLoss(
                class_priors=class_priors, tau=logit_adj_tau, label_smoothing=label_smoothing
            )
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def single_pass_loss(self, out: ModelOutput, targets: torch.Tensor) -> torch.Tensor:
        loss = self.primary(out.logits, targets)
        if out.text_logits is not None and self.aux_text_weight > 0 and out.text_logits is not out.logits:
            loss = loss + self.aux_text_weight * self.primary(out.text_logits, targets)
        if out.image_logits is not None and self.aux_image_weight > 0 and out.image_logits is not out.logits:
            loss = loss + self.aux_image_weight * self.primary(out.image_logits, targets)
        return loss

    def forward(
        self,
        out1: ModelOutput,
        targets: torch.Tensor,
        out2: Optional[ModelOutput] = None,
    ) -> torch.Tensor:
        if out2 is None or self.rdrop_alpha <= 0.0:
            return self.single_pass_loss(out1, targets)
        ce = 0.5 * (self.single_pass_loss(out1, targets) + self.single_pass_loss(out2, targets))
        kl = symmetric_kl_loss(out1.logits, out2.logits)
        return ce + self.rdrop_alpha * kl
