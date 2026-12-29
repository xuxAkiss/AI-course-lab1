"""Generate 300-DPI publication-grade figures for the Lab 5 PDF report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.preprocess import clean_text, read_text_file

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_exp_metrics(suite_dir: Path) -> Dict[str, Dict]:
    out = {}
    if not suite_dir.exists():
        return out
    for mf in sorted(suite_dir.glob("*/metrics.json")):
        out[mf.parent.name] = json.loads(mf.read_text(encoding="utf-8"))
    return out


def plot_fusion_comparison(fusion_dir: Path, save_path: Path) -> bool:
    exps = load_exp_metrics(fusion_dir)
    order = [
        ("F1_late_fusion", "Late Fusion"),
        ("F2_concat_mlp", "Concat MLP"),
        ("F3_bilinear_interaction", "Bilinear"),
        ("F4_gmu_only", "GMU Only"),
        ("F5_cross_attn_only", "Cross-Attn"),
        ("F6_cmag_full", "CMAG-Net\n(Ours)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in exps]
    if len(present) < 2:
        return False

    labels = [lbl for _, lbl in present]
    accs = [exps[k]["best_val_metrics"]["accuracy"] * 100 for k, _ in present]
    f1s = [exps[k]["best_val_metrics"]["macro_f1"] * 100 for k, _ in present]
    neus = [exps[k]["best_val_metrics"]["per_class"]["neutral"]["f1"] * 100 for k, _ in present]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=300)
    b1 = ax.bar(x - w, accs, width=w, label="Accuracy (%)", color="#2E86AB")
    b2 = ax.bar(x, f1s, width=w, label="Macro-F1 (%)", color="#EE6C4D")
    b3 = ax.bar(x + w, neus, width=w, label="Neutral-F1 (%)", color="#EDAE49")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(accs + f1s + neus) + 12)
    ax.set_title("Controlled Fusion Architecture Comparison (Identical CLIP ViT-B/16 Backbone)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_unimodal_ablation(exp_root: Path, save_path: Path) -> bool:
    unimodal = load_exp_metrics(exp_root / "unimodal")
    backbones = load_exp_metrics(exp_root / "backbones")

    pairs = []
    if "U1_clip_base_text_only" in unimodal and "U2_clip_base_image_only" in unimodal and "B5_clip_base_p16" in backbones:
        pairs.append(("CLIP ViT-B/16", unimodal["U1_clip_base_text_only"], unimodal["U2_clip_base_image_only"], backbones["B5_clip_base_p16"]))
    if "U3_clip_large_text_only" in unimodal and "U4_clip_large_image_only" in unimodal and "B6_clip_large_p14" in backbones:
        pairs.append(("CLIP ViT-L/14", unimodal["U3_clip_large_text_only"], unimodal["U4_clip_large_image_only"], backbones["B6_clip_large_p14"]))
    if not pairs:
        return False

    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.0), dpi=300)
    if len(pairs) == 1:
        axes = [axes]

    for ax, (title, txt_m, img_m, mm_m) in zip(axes, pairs):
        cats = ["Image-Only", "Text-Only", "Multimodal\n(CMAG-Net)"]
        accs = [
            img_m["best_val_metrics"]["accuracy"] * 100,
            txt_m["best_val_metrics"]["accuracy"] * 100,
            mm_m["best_val_metrics"]["accuracy"] * 100,
        ]
        f1s = [
            img_m["best_val_metrics"]["macro_f1"] * 100,
            txt_m["best_val_metrics"]["macro_f1"] * 100,
            mm_m["best_val_metrics"]["macro_f1"] * 100,
        ]
        x = np.arange(len(cats))
        w = 0.32
        b1 = ax.bar(x - w / 2, accs, width=w, label="Accuracy (%)", color="#3D5A80")
        b2 = ax.bar(x + w / 2, f1s, width=w, label="Macro-F1 (%)", color="#EE6C4D")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, max(accs + f1s) + 14)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"Modality Ablation ({title})")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_confusion_and_gates(oof_npz_path: Path, data_dir: Path, save_cm: Path, save_gates: Path) -> bool:
    if not oof_npz_path.exists():
        return False
    npz = np.load(oof_npz_path, allow_pickle=True)
    labels = npz["labels"]
    preds = npz["probs"].argmax(axis=1)
    guids = [str(g) for g in npz["guids"].tolist()]
    gates = npz["gate_weights"]

    # 1. Normalized + Count Confusion Matrix
    cm = np.zeros((3, 3), dtype=int)
    for y, p in zip(labels, preds):
        cm[int(y), int(p)] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=300)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cls_names = ["Negative", "Neutral", "Positive"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(cls_names)
    ax.set_yticklabels(cls_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Validation Confusion Matrix (Row-Normalized)")
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.55 else "#111"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    save_cm.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_cm, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. GMU Adaptive Gate Weight Distribution (Empty/Short vs Rich Text)
    if gates.size == len(guids):
        buckets: Dict[str, List[float]] = {"Degenerate\n([empty]/<=3w)": [], "Short\n(4-10w)": [], "Rich Text\n(>10w)": []}
        for g, gw in zip(guids, gates):
            raw, _ = read_text_file(data_dir / f"{g}.txt")
            cln = clean_text(raw, mode="clean_keep_hashtag")
            wc = 0 if cln == "[empty]" else len(cln.split())
            if wc <= 3:
                buckets["Degenerate\n([empty]/<=3w)"].append(float(gw))
            elif wc <= 10:
                buckets["Short\n(4-10w)"].append(float(gw))
            else:
                buckets["Rich Text\n(>10w)"].append(float(gw))

        fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=300)
        keys = list(buckets.keys())
        data = [buckets[k] for k in keys if buckets[k]]
        valid_keys = [k for k in keys if buckets[k]]
        bp = ax.boxplot(data, tick_labels=valid_keys, patch_artist=True, widths=0.45)
        colors = ["#EE6C4D", "#EDAE49", "#2E86AB"]
        for patch, c in zip(bp["boxes"], colors[: len(data)]):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        for i, vals in enumerate(data, start=1):
            ax.text(i, np.median(vals) + 0.015, f"med={np.median(vals):.3f}\n(n={len(vals)})", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Learned GMU Text-Modality Gate Weight g")
        ax.set_title("Adaptive GMU Gate Shifts Away from Degenerate Text")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        fig.savefig(save_gates, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return True


def plot_bad_case_grid(bad_cases_csv: Path, data_dir: Path, save_path: Path, n_cases: int = 4) -> bool:
    if not bad_cases_csv.exists():
        return False
    df = pd.read_csv(bad_cases_csv, dtype={"guid": str})
    if df.empty:
        return False

    # Select diverse high-confidence errors across distinct true->pred transitions
    chosen = []
    seen_pairs = set()
    for _, row in df.iterrows():
        pair = (row["true_tag"], row["pred_tag"])
        if pair not in seen_pairs:
            chosen.append(row)
            seen_pairs.add(pair)
        if len(chosen) >= n_cases:
            break
    if len(chosen) < n_cases:
        for _, row in df.iterrows():
            if len(chosen) >= n_cases:
                break
            if row["guid"] not in {c["guid"] for c in chosen}:
                chosen.append(row)

    fig, axes = plt.subplots(1, len(chosen), figsize=(3.2 * len(chosen), 4.0), dpi=300)
    if len(chosen) == 1:
        axes = [axes]
    for ax, row in zip(axes, chosen):
        img = Image.open(data_dir / f"{row['guid']}.jpg").convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        txt = str(row["text_clean"])
        if len(txt) > 58:
            txt = txt[:55] + "..."
        ax.set_title(
            f"GUID {row['guid']}\nTrue: {row['true_tag']} | Pred: {row['pred_tag']} ({row['pred_conf']:.2f})",
            fontsize=8.5,
            color="#B22222",
        )
        ax.text(0.5, -0.06, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, wrap=True)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report figures from completed experiments.")
    parser.add_argument("--exp-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--oof-npz", type=Path, default=Path("outputs/kfold/clip_large_cmag/oof_full.npz"))
    parser.add_argument("--bad-cases", type=Path, default=Path("outputs/experiments/backbones/B6_clip_large_p14/bad_cases.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data_raw/project5/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    built = []
    if plot_fusion_comparison(args.exp_root / "fusion", args.fig_dir / "fig2_fusion_comparison.png"):
        built.append("fig2_fusion_comparison.png")
    if plot_unimodal_ablation(args.exp_root, args.fig_dir / "fig3_unimodal_ablation.png"):
        built.append("fig3_unimodal_ablation.png")
    if plot_confusion_and_gates(args.oof_npz, args.data_dir, args.fig_dir / "fig4_confusion_matrix.png", args.fig_dir / "fig5_gmu_gates.png"):
        built.extend(["fig4_confusion_matrix.png", "fig5_gmu_gates.png"])
    if plot_bad_case_grid(args.bad_cases, args.data_dir, args.fig_dir / "fig6_bad_cases.png"):
        built.append("fig6_bad_cases.png")
    print("Generated figures:", built if built else "None yet (run GPU experiments first).")


if __name__ == "__main__":
    main()
