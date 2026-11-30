"""Evaluation, confusion matrix, error analysis, and Grad-CAM visualization."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_dataloaders,
)
from src.gradcam import GradCAM, get_target_layer
from src.models import PRETRAINED_ARCHS, build_model
from src.utils import CIFAR10_CLASSES, get_device


plt.rcParams["axes.unicode_minus"] = False


def denormalize(img_tensor: torch.Tensor, use_imagenet: bool) -> np.ndarray:
    """Convert a normalized CHW tensor back to uint8-range [0, 1] HWC array."""
    mean = np.array(IMAGENET_MEAN if use_imagenet else CIFAR10_MEAN)
    std = np.array(IMAGENET_STD if use_imagenet else CIFAR10_STD)
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0.0, 1.0)


def plot_training_curves(run_dirs: List[Path], save_path: Path) -> None:
    """Plot Train/Val Loss and Accuracy curves; use 3-group panels when comparing >=4 runs."""
    if len(run_dirs) >= 4:
        groups = [
            ("Baseline & No-Aug (exp1-exp2)", [d for d in run_dirs if "exp1" in d.name or "exp2" in d.name]),
            ("Augmentation & SE (exp3-exp5)", [d for d in run_dirs if "exp3" in d.name or "exp4" in d.name or "exp5" in d.name]),
            ("Pretrained Fine-tuning (exp6-exp7)", [d for d in run_dirs if "exp6" in d.name or "exp7" in d.name]),
        ]
        markers = ["o", "s", "^", "D"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))
        for col, (g_title, g_dirs) in enumerate(groups):
            for idx, rdir in enumerate(g_dirs):
                hist_file = rdir / "history.json"
                if not hist_file.exists():
                    continue
                with open(hist_file, "r", encoding="utf-8") as f:
                    hist = json.load(f)
                epochs = range(1, len(hist["train_loss"]) + 1)
                mk = markers[idx % len(markers)]
                step = max(1, len(epochs) // 8)
                label = rdir.name
                axes[0, col].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.55)
                axes[0, col].plot(epochs, hist["val_loss"], linewidth=1.8, marker=mk, markevery=step, markersize=4, label=f"{label} (val)")
                axes[1, col].plot(epochs, [a * 100 for a in hist["train_acc"]], linestyle="--", alpha=0.55)
                axes[1, col].plot(epochs, [a * 100 for a in hist["val_acc"]], linewidth=1.8, marker=mk, markevery=step, markersize=4, label=f"{label} (val)")
            axes[0, col].set_title(f"{g_title} — Loss", fontsize=10)
            axes[0, col].set_ylabel("Loss")
            axes[0, col].grid(True, alpha=0.3)
            axes[0, col].legend(fontsize=7.5)
            axes[1, col].set_title(f"{g_title} — Accuracy", fontsize=10)
            axes[1, col].set_xlabel("Epoch")
            axes[1, col].set_ylabel("Accuracy (%)")
            axes[1, col].grid(True, alpha=0.3)
            axes[1, col].legend(fontsize=7.5)
        plt.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=220)
        plt.close()
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for rdir in run_dirs:
        hist_file = rdir / "history.json"
        if not hist_file.exists():
            continue
        with open(hist_file, "r", encoding="utf-8") as f:
            hist = json.load(f)
        epochs = range(1, len(hist["train_loss"]) + 1)
        label = rdir.name
        axes[0].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.55, label=f"{label} (train)")
        axes[0].plot(epochs, hist["val_loss"], linewidth=2, label=f"{label} (val)")
        axes[1].plot(epochs, [a * 100 for a in hist["train_acc"]], linestyle="--", alpha=0.55, label=f"{label} (train)")
        axes[1].plot(epochs, [a * 100 for a in hist["val_acc"]], linewidth=2, label=f"{label} (val)")

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Training & Validation Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    targets: np.ndarray, preds: np.ndarray, save_path: Path, title: str
) -> None:
    """Plot normalized and raw count 10x10 confusion matrix."""
    cm = confusion_matrix(targets, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(
        cm_norm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ax=ax,
    )
    ax.set_title(f"{title} — Confusion Matrix (%)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_per_class_accuracy(
    targets: np.ndarray, preds: np.ndarray, save_path: Path, title: str
) -> None:
    """Plot per-class test accuracy bar chart."""
    accs = [
        float((preds[targets == i] == i).mean()) * 100
        for i in range(len(CIFAR10_CLASSES))
    ]
    overall = float((preds == targets).mean()) * 100

    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(CIFAR10_CLASSES, accs, color="#3b82f6", edgecolor="#1d4ed8")
    ax.axhline(overall, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Overall: {overall:.2f}%")
    for bar, val in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, 105)
    ax.set_title(f"{title} — Per-Class Test Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_misclassified_and_gradcam(
    model: torch.nn.Module,
    model_name: str,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_imagenet: bool,
    run_dir: Path,
    max_samples: int = 12,
) -> None:
    """Visualize misclassified examples and Grad-CAM attention maps."""
    model.eval()
    mis_imgs, mis_true, mis_pred, mis_conf = [], [], [], []
    cor_imgs, cor_true = [], []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            for i in range(images.size(0)):
                t = int(targets[i].item())
                p = int(preds[i].item())
                c = float(confs[i].item())
                if p != t and len(mis_imgs) < max_samples:
                    mis_imgs.append(images[i].cpu())
                    mis_true.append(t)
                    mis_pred.append(p)
                    mis_conf.append(c)
                elif p == t and len(cor_imgs) < 6:
                    cor_imgs.append(images[i].cpu())
                    cor_true.append(t)
            if len(mis_imgs) >= max_samples and len(cor_imgs) >= 6:
                break

    # 1. Misclassified grid
    if mis_imgs:
        cols = 4
        rows = (len(mis_imgs) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(11, 2.8 * rows))
        axes = np.array(axes).reshape(-1)
        for idx, ax in enumerate(axes):
            ax.axis("off")
            if idx < len(mis_imgs):
                img_np = denormalize(mis_imgs[idx], use_imagenet)
                ax.imshow(img_np)
                ax.set_title(
                    f"T: {CIFAR10_CLASSES[mis_true[idx]]}\n"
                    f"P: {CIFAR10_CLASSES[mis_pred[idx]]} ({mis_conf[idx]*100:.1f}%)",
                    fontsize=9,
                    color="#b91c1c",
                )
        plt.suptitle("Misclassified Test Samples", fontsize=12)
        plt.tight_layout()
        plt.savefig(run_dir / "misclassified.png", dpi=200)
        plt.close()

    # 2. Grad-CAM on 2 correct + 2 misclassified samples (large & readable)
    if model_name == "vit_b_16_pretrained":
        return
    target_layer = get_target_layer(model, model_name)
    cam_engine = GradCAM(model, target_layer)
    try:
        samples = [(img, t, t, True) for img, t in zip(cor_imgs[:2], cor_true[:2])] + [
            (img, t, p, False)
            for img, t, p in zip(mis_imgs[:2], mis_true[:2], mis_pred[:2])
        ]
        if not samples:
            return
        fig, axes = plt.subplots(2, len(samples), figsize=(3.0 * len(samples), 5.6))
        for col, (img, t, p, is_ok) in enumerate(samples):
            inp = img.unsqueeze(0).to(device)
            heatmap = cam_engine(inp, class_idx=p)
            orig = denormalize(img, use_imagenet)

            axes[0, col].imshow(orig)
            axes[0, col].axis("off")
            tag = "OK" if is_ok else "ERR"
            color = "#15803d" if is_ok else "#b91c1c"
            axes[0, col].set_title(
                f"({col+1}) [{tag}] T:{CIFAR10_CLASSES[t]}\nP:{CIFAR10_CLASSES[p]}",
                fontsize=10.5,
                color=color,
            )

            axes[1, col].imshow(orig)
            axes[1, col].imshow(heatmap, cmap="jet", alpha=0.48)
            axes[1, col].axis("off")
            axes[1, col].set_title("Grad-CAM", fontsize=10.0)

        plt.tight_layout()
        plt.savefig(run_dir / "gradcam.png", dpi=220)
        plt.close()
    finally:
        cam_engine.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 checkpoints")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to a run output dir")
    parser.add_argument("--compare-dirs", nargs="*", default=[], help="Run dirs for curve comparison")
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    device = get_device()
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    is_pretrained = model_name in PRETRAINED_ARCHS
    img_size = 224 if is_pretrained else 32

    _, _, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=128,
        aug_mode="none",
        img_size=img_size,
        use_imagenet_stats=is_pretrained,
        num_workers=2,
    )

    model = build_model(model_name, num_classes=10, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    all_preds, all_targets = [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
            all_preds.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    acc = float((preds == targets).mean())
    print(f"[{run_dir.name}] Test Accuracy: {acc*100:.2f}%")
    print(classification_report(targets, preds, target_names=CIFAR10_CLASSES, digits=4))

    plot_confusion_matrix(targets, preds, run_dir / "confusion_matrix.png", run_dir.name)
    plot_per_class_accuracy(targets, preds, run_dir / "per_class_acc.png", run_dir.name)
    plot_training_curves([run_dir], run_dir / "curves.png")
    plot_misclassified_and_gradcam(
        model, model_name, test_loader, device, is_pretrained, run_dir
    )

    if args.compare_dirs:
        dirs = [Path(d) for d in args.compare_dirs]
        plot_training_curves(dirs, Path("./outputs/comparison_curves.png"))


if __name__ == "__main__":
    main()
