"""Unified training script for CIFAR-10 classification experiments."""

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from src.dataset import get_dataloaders, mixup_data
from src.losses import build_criterion, mixup_criterion
from src.models import PRETRAINED_ARCHS, build_model
from src.utils import (
    CIFAR10_CLASSES,
    EarlyStopping,
    count_parameters,
    get_device,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 models")
    parser.add_argument(
        "--model",
        type=str,
        default="cifar_resnet18_se",
        choices=[
            "baseline_cnn",
            "cifar_resnet18",
            "cifar_resnet18_se",
            "resnet18_pretrained",
            "mobilenet_v2_pretrained",
            "vit_b_16_pretrained",
        ],
    )
    parser.add_argument("--aug", type=str, default="basic", choices=["none", "basic", "strong"])
    parser.add_argument("--mixup-prob", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    mixup_prob: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        use_mixup = mixup_prob > 0.0 and np.random.rand() < mixup_prob
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if use_mixup:
                mixed_x, y_a, y_b, lam = mixup_data(images, targets, alpha=0.4)
                outputs = model(mixed_x)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        if use_mixup:
            correct += (
                lam * (preds == y_a).sum().item()
                + (1.0 - lam) * (preds == y_b).sum().item()
            )
        else:
            correct += (preds == targets).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    use_amp = device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)
        total_loss += loss.item() * images.size(0)
        all_preds.append(outputs.argmax(dim=1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    preds_arr = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    acc = float((preds_arr == targets_arr).mean())
    return total_loss / len(targets_arr), acc, preds_arr, targets_arr


def build_optimizer_and_scheduler(
    model: nn.Module, args: argparse.Namespace
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    if args.optimizer == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
            nesterov=True,
        )
    else:
        optimizer = AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    warmup = min(args.warmup_epochs, max(1, args.epochs - 1))
    scheduler1 = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    scheduler2 = CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - warmup), eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup]
    )
    return optimizer, scheduler


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    is_pretrained = args.model in PRETRAINED_ARCHS
    img_size = 224 if is_pretrained else 32
    run_name = args.run_name or f"{args.model}_{args.aug}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_ratio=0.1,
        aug_mode=args.aug,
        img_size=img_size,
        use_imagenet_stats=is_pretrained,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = build_model(args.model, num_classes=10, pretrained=True).to(device)
    criterion = build_criterion(label_smoothing=args.label_smoothing)
    optimizer, scheduler = build_optimizer_and_scheduler(model, args)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    early_stopper = EarlyStopping(patience=args.patience)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    print(
        f"[{run_name}] device={device}, params={count_parameters(model):,}, "
        f"img_size={img_size}, aug={args.aug}, mixup={args.mixup_prob}, "
        f"ls={args.label_smoothing}"
    )

    pbar = tqdm(range(1, args.epochs + 1), desc=run_name)
    for epoch in pbar:
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args.mixup_prob
        )
        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 5))
        history["train_acc"].append(round(tr_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(round(current_lr, 7))

        if early_stopper.step(val_acc):
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": args.model,
                    "state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "args": vars(args),
                },
                run_dir / "best.pt",
            )

        pbar.set_postfix(
            tr_acc=f"{tr_acc*100:.2f}%",
            val_acc=f"{val_acc*100:.2f}%",
            best=f"{best_val_acc*100:.2f}%",
        )
        if early_stopper.should_stop:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    elapsed = time.time() - start_time
    save_json(history, run_dir / "history.json")

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_loss, test_acc, preds, targets = evaluate_loader(
        model, test_loader, criterion, device
    )

    per_class_acc = {}
    for idx, cls_name in enumerate(CIFAR10_CLASSES):
        mask = targets == idx
        per_class_acc[cls_name] = round(float((preds[mask] == targets[mask]).mean()), 5)

    summary = {
        "run_name": run_name,
        "model": args.model,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 5),
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 5),
        "elapsed_sec": round(elapsed, 1),
        "per_class_acc": per_class_acc,
        "args": vars(args),
    }
    save_json(summary, run_dir / "summary.json")
    print(
        f"[{run_name}] Done in {elapsed:.1f}s | Best Val: {best_val_acc*100:.2f}% "
        f"(ep {best_epoch}) | Test Acc: {test_acc*100:.2f}%"
    )


if __name__ == "__main__":
    main()
