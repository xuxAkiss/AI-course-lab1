"""Comprehensive EDA, deterministic 5-Fold split generation, and EDA figure plotting."""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.data.preprocess import LABEL2ID, clean_text, read_text_file
from src.utils.config import save_json


def detect_script(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "Chinese"
    if re.search(r"[\u0400-\u04ff]", text):
        return "Cyrillic"
    if re.search(r"[\u00c0-\u024f]", text):
        return "Latin-Ext"
    return "ASCII (EN)"


def build_union_find_groups(txt_hashes: List[str], img_hashes: List[str]) -> List[int]:
    """Group samples that share either an identical text or an identical image."""
    n = len(txt_hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen_t: Dict[str, int] = {}
    seen_i: Dict[str, int] = {}
    for idx, (th, ih) in enumerate(zip(txt_hashes, img_hashes)):
        if th in seen_t:
            union(idx, seen_t[th])
        else:
            seen_t[th] = idx
        if ih in seen_i:
            union(idx, seen_i[ih])
        else:
            seen_i[ih] = idx

    return [find(i) for i in range(n)]


def run_eda(
    data_root: Path,
    out_eda_dir: Path,
    out_splits_dir: Path,
    out_fig_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
) -> None:
    out_eda_dir.mkdir(parents=True, exist_ok=True)
    out_splits_dir.mkdir(parents=True, exist_ok=True)
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    data_dir = data_root / "data"
    train_df = pd.read_csv(data_root / "train.txt", dtype={"guid": str, "tag": str})
    test_df = pd.read_csv(data_root / "test_without_label.txt", dtype={"guid": str, "tag": str})

    def enrich_df(df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
        rows = []
        for _, row in df.iterrows():
            guid = str(row["guid"]).strip()
            txt_path = data_dir / f"{guid}.txt"
            img_path = data_dir / f"{guid}.jpg"
            raw_bytes = txt_path.read_bytes()
            txt_raw, enc = read_text_file(txt_path, decode_mode="gb18030_fallback")
            txt_clean = clean_text(txt_raw, mode="clean_keep_hashtag")
            txt_hash = hashlib.md5(raw_bytes.strip()).hexdigest()
            img_bytes = img_path.read_bytes()
            img_hash = hashlib.md5(img_bytes).hexdigest()
            with Image.open(img_path) as im:
                w, h = im.size
                mode = im.mode
            rows.append(
                {
                    "guid": guid,
                    "tag": row["tag"],
                    "label": LABEL2ID[row["tag"]] if is_train else -1,
                    "encoding": enc,
                    "script": detect_script(txt_raw),
                    "raw_len": len(txt_raw.strip()),
                    "clean_len": len(txt_clean),
                    "word_count": len(txt_clean.split()),
                    "has_url": int(bool(re.search(r"https?://|htt…|http\S*", txt_raw, re.I))),
                    "has_rt": int(bool(re.match(r"^\s*RT\s+", txt_raw))),
                    "has_mention": int("@" in txt_raw),
                    "has_hashtag": int("#" in txt_raw),
                    "has_qmarks": int("??" in txt_raw),
                    "img_w": w,
                    "img_h": h,
                    "img_aspect": round(w / max(h, 1), 3),
                    "img_mode": mode,
                    "txt_hash": txt_hash,
                    "img_hash": img_hash,
                    "text_raw": txt_raw.strip(),
                    "text_clean": txt_clean,
                }
            )
        return pd.DataFrame(rows)

    train_meta = enrich_df(train_df, is_train=True)
    test_meta = enrich_df(test_df, is_train=False)

    # 1. Stratified 5-Fold CV (standard)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_meta["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(train_meta, train_meta["label"])):
        train_meta.loc[val_idx, "fold"] = fold_idx

    # 2. StratifiedGroupKFold 5-Fold CV (strictly leak-free across duplicate text/image groups)
    groups = build_union_find_groups(
        train_meta["txt_hash"].tolist(), train_meta["img_hash"].tolist()
    )
    train_meta["dup_group"] = groups
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_meta["group_fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(train_meta, train_meta["label"], groups)):
        train_meta.loc[val_idx, "group_fold"] = fold_idx

    # Save splits (minimal clean columns + full metadata)
    split_cols = ["guid", "tag", "label", "fold", "group_fold", "dup_group", "encoding", "script"]
    train_meta[split_cols].to_csv(out_splits_dir / "train_folds.csv", index=False)
    test_meta[["guid", "tag", "encoding", "script"]].to_csv(
        out_splits_dir / "test_meta.csv", index=False
    )

    # Duplicate & conflict audit
    txt_groups = train_meta.groupby("txt_hash")["tag"].agg(list)
    dup_txt = txt_groups[txt_groups.map(len) > 1]
    conflict_txt = dup_txt[dup_txt.map(lambda xs: len(set(xs)) > 1)]

    img_groups = train_meta.groupby("img_hash")["tag"].agg(list)
    dup_img = img_groups[img_groups.map(len) > 1]
    conflict_img = dup_img[dup_img.map(lambda xs: len(set(xs)) > 1)]

    # Top hashtags overall & per class
    tag_re = re.compile(r"#([\w\u00c0-\u024f\u3040-\u30ff\u4e00-\u9fff]+)")
    top_hashtags = {}
    for cls in ["positive", "neutral", "negative"]:
        c = Counter()
        for t in train_meta.loc[train_meta["tag"] == cls, "text_raw"]:
            for m in tag_re.findall(t):
                c[m.lower()] += 1
        top_hashtags[cls] = c.most_common(12)

    all_meta = pd.concat([train_meta.assign(split="train"), test_meta.assign(split="test")], ignore_index=True)

    summary = {
        "n_train": int(len(train_meta)),
        "n_test": int(len(test_meta)),
        "n_total_data_files": len(list(data_dir.glob("*.txt"))),
        "n_unused_data_files": len(list(data_dir.glob("*.txt"))) - len(all_meta),
        "train_label_counts": train_meta["tag"].value_counts().to_dict(),
        "train_label_ratios": {
            k: round(v / len(train_meta), 4)
            for k, v in train_meta["tag"].value_counts().to_dict().items()
        },
        "encoding_counts_all": all_meta["encoding"].value_counts().to_dict(),
        "encoding_counts_train": train_meta["encoding"].value_counts().to_dict(),
        "encoding_counts_test": test_meta["encoding"].value_counts().to_dict(),
        "script_counts_train": train_meta["script"].value_counts().to_dict(),
        "artifacts_train_pct": {
            col: round(float(train_meta[col].mean() * 100), 2)
            for col in ["has_url", "has_rt", "has_mention", "has_hashtag", "has_qmarks"]
        },
        "text_char_len_train": {
            "raw_min": int(train_meta["raw_len"].min()),
            "raw_median": float(train_meta["raw_len"].median()),
            "raw_mean": round(float(train_meta["raw_len"].mean()), 2),
            "raw_max": int(train_meta["raw_len"].max()),
            "clean_median": float(train_meta["clean_len"].median()),
            "clean_mean": round(float(train_meta["clean_len"].mean()), 2),
            "clean_empty_fallback": int((train_meta["text_clean"] == "[empty]").sum()),
        },
        "image_stats_all": {
            "modes": all_meta["img_mode"].value_counts().to_dict(),
            "width_min_med_max": [
                int(all_meta["img_w"].min()),
                int(all_meta["img_w"].median()),
                int(all_meta["img_w"].max()),
            ],
            "height_min_med_max": [
                int(all_meta["img_h"].min()),
                int(all_meta["img_h"].median()),
                int(all_meta["img_h"].max()),
            ],
        },
        "duplicates": {
            "train_dup_text_groups": int(len(dup_txt)),
            "train_conflict_text_groups": int(len(conflict_txt)),
            "train_dup_img_groups": int(len(dup_img)),
            "train_conflict_img_groups": int(len(conflict_img)),
            "test_texts_in_train": int(test_meta["txt_hash"].isin(set(train_meta["txt_hash"])).sum()),
            "test_imgs_in_train": int(test_meta["img_hash"].isin(set(train_meta["img_hash"])).sum()),
        },
        "fold_label_dist": {
            f"fold_{f}": train_meta.loc[train_meta["fold"] == f, "tag"].value_counts().to_dict()
            for f in range(n_splits)
        },
        "group_fold_label_dist": {
            f"fold_{f}": train_meta.loc[train_meta["group_fold"] == f, "tag"].value_counts().to_dict()
            for f in range(n_splits)
        },
        "top_hashtags_by_class": top_hashtags,
    }
    save_json(summary, out_eda_dir / "eda_summary.json")

    # Save concrete GB18030 + conflict examples for report case table
    gb_examples = train_meta[train_meta["encoding"] == "gb18030"][
        ["guid", "tag", "script", "text_raw", "text_clean"]
    ].head(15)
    gb_examples.to_csv(out_eda_dir / "gb18030_examples.csv", index=False)

    # Plot publication-quality 2x2 EDA figure
    plot_eda_figure(train_meta, all_meta, out_fig_dir / "fig1_eda_overview.png")
    print(f"EDA complete! Summary saved to {out_eda_dir / 'eda_summary.json'}")
    print(f"Splits saved to {out_splits_dir / 'train_folds.csv'}")
    print(f"Figure saved to {out_fig_dir / 'fig1_eda_overview.png'}")


def plot_eda_figure(train_meta: pd.DataFrame, all_meta: pd.DataFrame, save_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=300)
    palette = {"positive": "#2E86AB", "negative": "#D1495B", "neutral": "#EDAE49"}

    # Panel A: Class Distribution (Imbalance)
    ax = axes[0, 0]
    order = ["positive", "negative", "neutral"]
    counts = [int((train_meta["tag"] == c).sum()) for c in order]
    bars = ax.bar(order, counts, color=[palette[c] for c in order], width=0.55, edgecolor="#222", linewidth=0.7)
    for bar, cnt in zip(bars, counts):
        pct = cnt / len(train_meta) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 45,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_ylabel("Sample Count")
    ax.set_title("(a) Training Class Distribution (5.7:1 Imbalance)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Text File Encoding Audit (All 4,511 samples)
    ax = axes[0, 1]
    enc_counts = all_meta["encoding"].value_counts()
    enc_labels = [f"{k.upper()}\n({v}, {v/len(all_meta)*100:.1f}%)" for k, v in enc_counts.items()]
    enc_colors = ["#3D5A80", "#EE6C4D", "#98C1D9"][: len(enc_counts)]
    wedges, _ = ax.pie(
        enc_counts.values,
        labels=enc_labels,
        colors=enc_colors,
        startangle=35,
        radius=0.88,
        labeldistance=1.12,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5, "width": 0.40},
        textprops={"fontsize": 9.2, "fontweight": "bold"},
    )
    ax.text(0, 0, f"N = {len(all_meta)}\nTexts", ha="center", va="center", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) Text Encoding Audit (GB18030 Trap)", pad=10)

    # Panel C: Twitter Artifact Prevalence by Sentiment Class
    ax = axes[1, 0]
    artifacts = ["has_mention", "has_hashtag", "has_rt", "has_url", "has_qmarks"]
    art_names = ["@Mention", "#Hashtag", "RT Prefix", "URL", "Broken '??'"]
    x = np.arange(len(artifacts))
    width = 0.25
    for idx, cls in enumerate(order):
        sub = train_meta[train_meta["tag"] == cls]
        vals = [sub[a].mean() * 100 for a in artifacts]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=cls.capitalize(), color=palette[cls], alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(art_names, fontsize=9)
    ax.set_ylabel("Prevalence (%)")
    ax.set_ylim(0, 68)
    ax.set_title("(c) Social Media Text Artifacts by Class")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Text Word Count Distribution After Cleaning
    ax = axes[1, 1]
    for cls in order:
        vals = train_meta.loc[train_meta["tag"] == cls, "word_count"]
        ax.hist(vals, bins=np.arange(0, 34, 2), density=True, alpha=0.45, label=f"{cls.capitalize()} (med={vals.median():.0f})", color=palette[cls], edgecolor="none")
        ax.hist(vals, bins=np.arange(0, 34, 2), density=True, histtype="step", linewidth=1.4, color=palette[cls])
    ax.set_xlabel("Cleaned Word Count")
    ax.set_ylabel("Density")
    ax.set_title("(d) Cleaned Text Word-Length Distribution")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.6)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 5 EDA and generate deterministic CV splits.")
    parser.add_argument("--data-root", type=Path, default=Path("data_raw/project5"))
    parser.add_argument("--out-eda", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--out-splits", type=Path, default=Path("outputs/splits"))
    parser.add_argument("--out-figs", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_eda(args.data_root, args.out_eda, args.out_splits, args.out_figs, args.n_splits, args.seed)


if __name__ == "__main__":
    main()
