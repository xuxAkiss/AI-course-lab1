"""Generate all 300-DPI publication-grade figures for the Lab 5 PDF report."""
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
from scipy.stats import mannwhitneyu

from src.data.preprocess import clean_text, read_text_file

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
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


def plot_fusion_and_components(fusion_dir: Path, prep_dir: Path, save_path: Path) -> bool:
    exps = load_exp_metrics(fusion_dir)
    prep = load_exp_metrics(prep_dir)
    order = [
        ("F2_concat_mlp", "Concat\nMLP"),
        ("F3_bilinear_interaction", "Bilinear"),
        ("F5_cross_attn_only", "Cross-\nAttn"),
        ("F4_gmu_only", "GMU\nOnly"),
        ("F1_late_fusion", "Late\nFusion"),
        ("F6_cmag_full", "CMAG\n(Ours)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in exps]
    if len(present) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left panel: 6 Controlled Fusion Architectures
    labels = [lbl for _, lbl in present]
    accs = [exps[k]["best_val_metrics"]["accuracy"] * 100 for k, _ in present]
    f1s = [exps[k]["best_val_metrics"]["macro_f1"] * 100 for k, _ in present]
    neus = [exps[k]["best_val_metrics"]["per_class"]["neutral"]["f1"] * 100 for k, _ in present]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, accs, width=w, label="Accuracy (%)", color="#2E86AB")
    b2 = ax1.bar(x, f1s, width=w, label="Macro-F1 (%)", color="#EE6C4D")
    b3 = ax1.bar(x + w, neus, width=w, label="Neutral-F1 (%)", color="#EDAE49")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(25, 86)
    ax1.set_title("(a) Controlled Fusion Architectures (CLIP ViT-B/16)")
    ax1.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Preprocessing & Augmentation Progression (P0 -> P3 -> P4)
    p_order = [
        ("P0_raw_utf8_ignore_noaug", "P0\nNaive"),
        ("P1_gb18030_raw_noaug", "P1\nGB18030"),
        ("P2a_clean_drop_hashtag", "P2a\nNo #Tag"),
        ("P3_clean_plus_std_aug", "P3\nClean+Aug"),
        ("P3b_clean_plus_strong_aug", "P3b\nStrongAug"),
        ("P4_clean_aug_plus_blip_caption", "P4\n+BLIP Cap"),
    ]
    p_present = [(k, lbl) for k, lbl in p_order if k in prep]
    px = np.arange(len(p_present))
    p_acc = [prep[k]["best_val_metrics"]["accuracy"] * 100 for k, _ in p_present]
    p_f1 = [prep[k]["best_val_metrics"]["macro_f1"] * 100 for k, _ in p_present]
    p_neu = [prep[k]["best_val_metrics"]["per_class"]["neutral"]["f1"] * 100 for k, _ in p_present]

    ax2.plot(px, p_acc, marker="o", linewidth=2.0, color="#2E86AB", label="Accuracy (%)")
    ax2.plot(px, p_f1, marker="s", linewidth=2.0, color="#EE6C4D", label="Macro-F1 (%)")
    ax2.plot(px, p_neu, marker="^", linewidth=2.0, color="#EDAE49", label="Neutral-F1 (%)")
    for i, (va, vf, vn) in enumerate(zip(p_acc, p_f1, p_neu)):
        ax2.text(i, va + 0.9, f"{va:.1f}", ha="center", fontsize=7.2, color="#2E86AB", fontweight="bold")
        ax2.text(i, vf + 0.9, f"{vf:.1f}", ha="center", fontsize=7.2, color="#EE6C4D")
        ax2.text(i, vn - 2.6, f"{vn:.1f}", ha="center", fontsize=7.2, color="#B87D0B")
    ax2.set_xticks(px)
    ax2.set_xticklabels([lbl for _, lbl in p_present], fontsize=7.8)
    ax2.set_ylim(32, 83)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Data Preprocessing & Augmentation Ablation")
    ax2.legend(frameon=False, ncol=3, loc="lower center", fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.4)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_backbones_and_unimodal(exp_root: Path, save_path: Path) -> bool:
    bb = load_exp_metrics(exp_root / "backbones")
    uni = load_exp_metrics(exp_root / "unimodal")
    prep = load_exp_metrics(exp_root / "prep")

    bb_order = [
        ("B2_roberta_vit_base", "RoBERTa\n+ViT-B"),
        ("B4_blip_base", "BLIP-ITM\n(384px)"),
        ("B1_bert_resnet50", "BERT\n+ResNet50"),
        ("B7_siglip_base_384", "SigLIP-B\n(384px)"),
        ("B3_deberta_clip_vision", "DeBERTa\n+CLIP-Vis"),
        ("B5_clip_base_p16", "CLIP-B/16\n(Aligned)"),
        ("B6_clip_large_p14", "CLIP-L/14\n(Aligned)"),
    ]
    present = [(k, lbl) for k, lbl in bb_order if k in bb]
    if len(present) < 3:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Backbone Paradigms (Multimodal Acc vs Masked Image-Only Acc!)
    x = np.arange(len(present))
    w = 0.34
    mm_acc = [bb[k]["best_val_metrics"]["accuracy"] * 100 for k, _ in present]
    img_acc = [bb[k]["masked_modality_ablation"]["mask_text_image_only"]["accuracy"] * 100 for k, _ in present]
    b1 = ax1.bar(x - w / 2, mm_acc, width=w, label="Multimodal Acc (%)", color="#2E86AB")
    b2 = ax1.bar(x + w / 2, img_acc, width=w, label="Vision-Only Masked Acc (%)", color="#98C1D9", edgecolor="#3D5A80", linewidth=0.7)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=7.8)
    ax1.set_ylim(55, 84)
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_title("(a) Backbone Paradigms: ImageNet Dual-Encoders vs Aligned VLMs")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Mandatory Retrained Unimodal Ablation (CLIP-B/16 & CLIP-L/14)
    groups = []
    if "U1_clip_base_text_only" in uni and "U2_clip_base_image_only" in uni:
        mm_b = prep.get("P3_clean_plus_std_aug", bb.get("B5_clip_base_p16"))
        groups.append(("CLIP-B/16", uni["U1_clip_base_text_only"], uni["U2_clip_base_image_only"], mm_b))
    if "U3_clip_large_text_only" in uni and "U4_clip_large_image_only" in uni and "B6_clip_large_p14" in bb:
        groups.append(("CLIP-L/14", uni["U3_clip_large_text_only"], uni["U4_clip_large_image_only"], bb["B6_clip_large_p14"]))

    if groups:
        gx = np.arange(len(groups))
        gw = 0.24
        txt_a = [g[1]["best_val_metrics"]["accuracy"] * 100 for g in groups]
        img_a = [g[2]["best_val_metrics"]["accuracy"] * 100 for g in groups]
        mm_a = [g[3]["best_val_metrics"]["accuracy"] * 100 for g in groups]
        txt_f = [g[1]["best_val_metrics"]["macro_f1"] * 100 for g in groups]
        img_f = [g[2]["best_val_metrics"]["macro_f1"] * 100 for g in groups]
        mm_f = [g[3]["best_val_metrics"]["macro_f1"] * 100 for g in groups]

        ba = ax2.bar(gx - gw, txt_a, width=gw, label="Text-Only", color="#EDAE49")
        bb_ = ax2.bar(gx, img_a, width=gw, label="Image-Only", color="#76B041")
        bc = ax2.bar(gx + gw, mm_a, width=gw, label="Multimodal CMAG", color="#EE6C4D")
        for bars, f1_vals in ((ba, txt_f), (bb_, img_f), (bc, mm_f)):
            for bar, f1v in zip(bars, f1_vals):
                v = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.5,
                    f"{v:.1f}%\n(F1:{f1v:.1f})",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )
        ax2.set_xticks(gx)
        ax2.set_xticklabels([g[0] for g in groups], fontsize=9.2, fontweight="bold")
        ax2.set_ylim(64, 86.5)
        ax2.set_ylabel("Validation Accuracy (%)")
        ax2.set_title("(b) Mandatory Unimodal vs. Multimodal Ablation")
        ax2.legend(frameon=False, ncol=3, loc="upper center", fontsize=8.0)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.4)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_iterations_and_cm(badcase_dir: Path, oof_npz_path: Path, save_path: Path) -> bool:
    iters = load_exp_metrics(badcase_dir)
    seq = [
        ("I0_baseline_ce", "Iter 0\nRaw CE"),
        ("I1c_logit_adjusted", "Iter 1\n+LogitAdj"),
        ("I2a_logit_adj_ls_ema", "Iter 2a\n+LS+EMA"),
        ("I2b_logit_adj_ls_rdrop_ema", "Iter 2b\n+R-Drop"),
        ("I3_group_kfold_leak_check", "Leak-Free\nGroupCV"),
    ]
    present = [(k, lbl) for k, lbl in seq if k in iters]
    if len(present) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Monotonic Bad-Case Iteration Trajectory + Dual-axis ECE
    x = np.arange(len(present))
    accs = [iters[k]["best_val_metrics"]["accuracy"] * 100 for k, _ in present]
    f1s = [iters[k]["best_val_metrics"]["macro_f1"] * 100 for k, _ in present]
    neus = [iters[k]["best_val_metrics"]["per_class"]["neutral"]["f1"] * 100 for k, _ in present]
    eces = [iters[k]["best_val_metrics"]["ece"] * 100 for k, _ in present]

    l1 = ax1.plot(x, accs, marker="o", linewidth=2.2, color="#2E86AB", label="Accuracy (%)")
    l2 = ax1.plot(x, f1s, marker="s", linewidth=2.2, color="#EE6C4D", label="Macro-F1 (%)")
    l3 = ax1.plot(x, neus, marker="^", linewidth=2.2, color="#EDAE49", label="Neutral-F1 (%)")
    for i, (va, vf, vn) in enumerate(zip(accs, f1s, neus)):
        ax1.text(i, va + 1.0, f"{va:.1f}", ha="center", fontsize=7.6, color="#2E86AB", fontweight="bold")
        ax1.text(i, vf + 1.0, f"{vf:.1f}", ha="center", fontsize=7.6, color="#EE6C4D", fontweight="bold")
        ax1.text(i, vn + 1.0, f"{vn:.1f}", ha="center", fontsize=7.6, color="#B87D0B", fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l4 = ax1_r.bar(x, eces, width=0.34, alpha=0.20, color="#6C757D", label="ECE (% ↓)")
    for i, ve in enumerate(eces):
        y_pos = ve * 0.62 if ve > 10 else max(ve * 0.45, 0.8)
        ax1_r.text(i, y_pos, f"ECE\n{ve:.1f}%", ha="center", va="center", fontsize=6.8, color="#343A40", fontweight="bold")
    ax1_r.set_ylabel("Calibration Error ECE (% ↓)", color="#495057")
    ax1_r.set_ylim(0, 34)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.3)
    ax1.set_ylim(34, 85)
    ax1.set_ylabel("Classification Score (%)")
    ax1.set_title("(a) Data-Driven Bad-Case Iterative Optimization")
    lines = l1 + l2 + l3 + [l4]
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right", fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)

    # Right: Confusion Matrix (5-Fold OOF or Ensemble OOF)
    if oof_npz_path.exists():
        npz = np.load(oof_npz_path, allow_pickle=True)
        labels = npz["labels"]
        preds = npz["probs"].argmax(axis=1)
        cm = np.zeros((3, 3), dtype=int)
        for y, p in zip(labels, preds):
            cm[int(y), int(p)] += 1
        title_cm = f"(b) 5-Fold Full OOF Confusion Matrix (N={len(labels)})"
    else:
        cm = np.array(iters[present[-2][0]]["best_val_metrics"]["confusion_matrix"])
        title_cm = "(b) Validation Confusion Matrix (Iter 2b)"

    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cls_names = ["Negative", "Neutral", "Positive"]
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(cls_names)
    ax2.set_yticklabels(cls_names)
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    ax2.set_title(title_cm)
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.52 else "#111"
            ax2.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=color, fontsize=8.8, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout(pad=1.4)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_bad_cases_and_gmu(
    bad_cases_csv: Path,
    gmu_oof_npz: Path,
    data_dir: Path,
    save_badcases: Path,
    save_gmu: Path,
) -> List[str]:
    built = []
    if bad_cases_csv.exists():
        df = pd.read_csv(bad_cases_csv, dtype={"guid": str})
        # Pick 4 illustrative real bad cases representing distinct failure modes
        preferred = ["925", "875", "3375", "2106"]
        chosen = []
        for g in preferred:
            sub = df[df["guid"] == g]
            if not sub.empty:
                chosen.append(sub.iloc[0])
        if len(chosen) < 4:
            for _, row in df.iterrows():
                if row["guid"] not in {c["guid"] for c in chosen}:
                    chosen.append(row)
                if len(chosen) >= 4:
                    break

        import textwrap
        fig, axes = plt.subplots(1, len(chosen), figsize=(12.0, 3.85), dpi=300)
        reasons = {
            "925": "Lexical Negativity vs. Positive Context",
            "875": "Unsplit Compound Hashtag & Calm Face",
            "3375": "Promotional Ad (Neutral vs. Upbeat)",
            "2106": "Sarcastic Meme Quote vs. Literal Text",
        }
        for ax, row in zip(axes, chosen):
            img = Image.open(data_dir / f"{row['guid']}.jpg").convert("RGB")
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#CCCCCC")
            txt = str(row["text_clean"]).strip('"').strip()
            if len(txt) > 54:
                txt = txt[:51] + "..."
            wrapped = textwrap.fill(f"\"{txt}\"", width=30)
            ax.set_title(
                f"GUID {row['guid']} | True: {row['true_tag']}\nPred: {row['pred_tag']} ({row['pred_conf']:.2f})",
                fontsize=8.3,
                color="#B22222",
                fontweight="bold",
            )
            tag = reasons.get(str(row["guid"]), "")
            ax.set_xlabel(f"{wrapped}\n[{tag}]", fontsize=7.0, color="#222")
        plt.subplots_adjust(wspace=0.22)
        save_badcases.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_badcases, dpi=300, bbox_inches="tight")
        plt.close(fig)
        built.append(save_badcases.name)

    if gmu_oof_npz.exists():
        npz = np.load(gmu_oof_npz, allow_pickle=True)
        gates = npz["gate_weights"]
        guids = [str(g) for g in npz["guids"].tolist()]
        if gates.size == len(guids):
            buckets: Dict[str, List[float]] = {
                "Degenerate\n([empty]/<=3w)": [],
                "Short\n(4-10w)": [],
                "Rich Text\n(>10w)": [],
            }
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

            k_low, k_mid, k_high = list(buckets.keys())
            p_val = None
            if buckets[k_low] and buckets[k_high]:
                _, p_val = mannwhitneyu(buckets[k_low], buckets[k_high], alternative="less")

            fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=300)
            keys = [k for k in buckets if buckets[k]]
            data = [buckets[k] for k in keys]
            bp = ax.boxplot(data, tick_labels=keys, patch_artist=True, widths=0.42, showfliers=False)
            for patch, c in zip(bp["boxes"], ["#EE6C4D", "#EDAE49", "#2E86AB"]):
                patch.set_facecolor(c)
                patch.set_alpha(0.78)
            for i, vals in enumerate(data, start=1):
                med = np.median(vals)
                hi = np.percentile(vals, 95)
                ax.text(i, hi + 0.0052, f"med={med:.4f}\n(n={len(vals)})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#102a43")
            p_txt = f" (Mann-Whitney p={p_val:.2e})" if p_val is not None else ""
            ax.set_ylim(0.464, 0.511)
            ax.set_ylabel("Mean GMU Text-Modality Gate g")
            ax.set_title(f"Adaptive GMU Gate vs. Text Richness{p_txt}", fontsize=9.2)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            plt.tight_layout()
            save_gmu.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_gmu, dpi=300, bbox_inches="tight")
            plt.close(fig)
            built.append(save_gmu.name)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all publication-grade figures for Lab 5.")
    parser.add_argument("--exp-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--oof-npz", type=Path, default=Path("outputs/kfold/clip_base_cmag_la/oof_full.npz"))
    parser.add_argument("--gmu-oof-npz", type=Path, default=Path("outputs/kfold/clip_base_cmag_la/oof_full.npz"))
    parser.add_argument("--bad-cases", type=Path, default=Path("outputs/experiments/backbones/B6_clip_large_p14/bad_cases.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data_raw/project5/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    built: List[str] = []
    if plot_fusion_and_components(args.exp_root / "fusion", args.exp_root / "prep", args.fig_dir / "fig2_fusion_prep.png"):
        built.append("fig2_fusion_prep.png")
    if plot_backbones_and_unimodal(args.exp_root, args.fig_dir / "fig3_backbones_unimodal.png"):
        built.append("fig3_backbones_unimodal.png")
    if plot_iterations_and_cm(args.exp_root / "badcase_iter", args.oof_npz, args.fig_dir / "fig4_iterations_cm.png"):
        built.append("fig4_iterations_cm.png")

    gmu_src = args.gmu_oof_npz if args.gmu_oof_npz.exists() else args.exp_root / "prep/P3_clean_plus_std_aug/val_oof.npz"
    built.extend(
        plot_bad_cases_and_gmu(
            args.bad_cases,
            gmu_src,
            args.data_dir,
            args.fig_dir / "fig5_bad_cases.png",
            args.fig_dir / "fig6_gmu_gates.png",
        )
    )
    print("Generated figures:", built)


if __name__ == "__main__":
    main()
