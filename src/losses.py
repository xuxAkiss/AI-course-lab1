"""Loss functions including Label Smoothing CrossEntropy and Mixup loss."""

import torch
import torch.nn as nn


def build_criterion(label_smoothing: float = 0.0) -> nn.Module:
    """Build classification loss with optional label smoothing."""
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Compute convex combination of losses for Mixup batches."""
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)
