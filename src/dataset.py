"""Dataset loading, stratified train/val splitting, and augmentation pipelines."""

from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    aug_mode: str = "basic",
    img_size: int = 32,
    use_imagenet_stats: bool = False,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build training and evaluation transform pipelines.

    Args:
        aug_mode: One of 'none', 'basic', 'strong'.
        img_size: Target spatial resolution (32 for native CIFAR, 224 for pretrained).
        use_imagenet_stats: Use ImageNet normalization when fine-tuning pretrained models.
    """
    mean = IMAGENET_MEAN if use_imagenet_stats else CIFAR10_MEAN
    std = IMAGENET_STD if use_imagenet_stats else CIFAR10_STD

    eval_ops = []
    if img_size != 32:
        eval_ops.append(transforms.Resize((img_size, img_size)))
    eval_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    eval_transform = transforms.Compose(eval_ops)

    train_ops = []
    if img_size != 32:
        train_ops.append(transforms.Resize((img_size, img_size)))

    if aug_mode == "none":
        pass
    elif aug_mode == "basic":
        padding = max(4, img_size // 8)
        train_ops.extend([
            transforms.RandomCrop(img_size, padding=padding),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    elif aug_mode == "strong":
        padding = max(4, img_size // 8)
        train_ops.extend([
            transforms.RandomCrop(img_size, padding=padding),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
        ])
    else:
        raise ValueError(f"Unknown aug_mode: {aug_mode}")

    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    if aug_mode == "strong":
        # RandomErasing acts as Cutout regularization on normalized tensors
        train_ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))

    train_transform = transforms.Compose(train_ops)
    return train_transform, eval_transform


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    val_ratio: float = 0.1,
    aug_mode: str = "basic",
    img_size: int = 32,
    use_imagenet_stats: bool = False,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create stratified train, validation, and test DataLoaders for CIFAR-10."""
    train_transform, eval_transform = build_transforms(
        aug_mode=aug_mode,
        img_size=img_size,
        use_imagenet_stats=use_imagenet_stats,
    )

    full_train_aug = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    full_train_eval = datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=eval_transform
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    targets = np.array(full_train_aug.targets)
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    train_subset = Subset(full_train_aug, train_idx)
    val_subset = Subset(full_train_eval, val_idx)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, test_loader


def mixup_data(
    x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply Mixup augmentation to a mini-batch."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    return mixed_x, y, y[index], lam
