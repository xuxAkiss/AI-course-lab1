"""Master experiment suite orchestrator with automatic checkpoint/resume and summary export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.engine.trainer import run_single_experiment
from src.utils.config import load_config, merge_overrides, save_json


def get_suites(caption_csv: str = "outputs/eda/blip_captions.csv") -> Dict[str, List[Tuple[str, str, List[str]]]]:
    """Define strictly controlled experiment suites (exp_id, config_path, overrides)."""
    suites: Dict[str, List[Tuple[str, str, List[str]]]] = {
        # Exp 1: Data Preprocessing & Augmentation Ablation (fixed CLIP-B/16 + CMAG)
        "prep": [
            ("P0_raw_utf8_ignore_noaug", "configs/clip_base_cmag.yaml", ["data.text_mode=raw_ignore", "data.image_aug=none"]),
            ("P1_gb18030_raw_noaug", "configs/clip_base_cmag.yaml", ["data.text_mode=gb18030_raw", "data.image_aug=none"]),
            ("P2a_clean_drop_hashtag", "configs/clip_base_cmag.yaml", ["data.text_mode=clean_drop_hashtag", "data.image_aug=none"]),
            ("P2b_clean_keep_hashtag", "configs/clip_base_cmag.yaml", ["data.text_mode=clean_keep_hashtag", "data.image_aug=none"]),
            ("P3_clean_plus_std_aug", "configs/clip_base_cmag.yaml", ["data.text_mode=clean_keep_hashtag", "data.image_aug=standard"]),
            ("P3b_clean_plus_strong_aug", "configs/clip_base_cmag.yaml", ["data.text_mode=clean_keep_hashtag", "data.image_aug=strong"]),
        ],
        # Exp 2: Fair Fusion Architecture Comparison (identical CLIP-B/16 backbone + P3 preprocessing)
        "fusion": [
            ("F1_late_fusion", "configs/clip_base_cmag.yaml", ["model.fusion_type=late", "model.modality_dropout_p=0.0"]),
            ("F2_concat_mlp", "configs/clip_base_cmag.yaml", ["model.fusion_type=concat", "model.modality_dropout_p=0.0", "model.use_aux_heads=false", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0"]),
            ("F3_bilinear_interaction", "configs/clip_base_cmag.yaml", ["model.fusion_type=bilinear", "model.modality_dropout_p=0.0", "model.use_aux_heads=false", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0"]),
            ("F4_gmu_only", "configs/clip_base_cmag.yaml", ["model.fusion_type=gmu", "model.modality_dropout_p=0.0", "model.use_aux_heads=false", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0"]),
            ("F5_cross_attn_only", "configs/clip_base_cmag.yaml", ["model.fusion_type=cross_attn", "model.modality_dropout_p=0.0", "model.use_aux_heads=false", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0"]),
            ("F6_cmag_full", "configs/clip_base_cmag.yaml", ["model.fusion_type=cmag"]),
            # Component ablations of CMAG-Net
            ("F6a_cmag_no_moddrop", "configs/clip_base_cmag.yaml", ["model.fusion_type=cmag", "model.modality_dropout_p=0.0"]),
            ("F6b_cmag_no_aux", "configs/clip_base_cmag.yaml", ["model.fusion_type=cmag", "model.use_aux_heads=false", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0"]),
            ("F6c_cmag_no_gmu", "configs/clip_base_cmag.yaml", ["model.fusion_type=cmag", "model.use_gmu=false"]),
        ],
        # Exp 3: Backbone Paradigm Comparison (Independent Dual-Encoders vs Native Aligned VLMs)
        "backbones": [
            ("B1_bert_resnet50", "configs/bert_resnet50_cmag.yaml", []),
            ("B2_roberta_vit_base", "configs/roberta_vit_cmag.yaml", []),
            ("B3_deberta_clip_vision", "configs/deberta_clipvis_cmag.yaml", []),
            ("B4_blip_base", "configs/blip_base_cmag.yaml", []),
            ("B5_clip_base_p16", "configs/clip_base_cmag.yaml", []),
            ("B6_clip_large_p14", "configs/clip_large_cmag.yaml", []),
            ("B7_siglip_base_384", "configs/siglip_base_cmag.yaml", []),
        ],
        # Exp 4: Mandatory Unimodal Ablation (Perspective A: retrain unimodal on exact same flagship backbone)
        "unimodal": [
            ("U1_clip_base_text_only", "configs/clip_base_cmag.yaml", ["model.modality_mode=text_only", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0", "train.run_masked_ablation=false"]),
            ("U2_clip_base_image_only", "configs/clip_base_cmag.yaml", ["model.modality_mode=image_only", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0", "train.run_masked_ablation=false"]),
            ("U3_clip_large_text_only", "configs/clip_large_cmag.yaml", ["model.modality_mode=text_only", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0", "train.run_masked_ablation=false"]),
            ("U4_clip_large_image_only", "configs/clip_large_cmag.yaml", ["model.modality_mode=image_only", "loss.aux_text_weight=0.0", "loss.aux_image_weight=0.0", "train.run_masked_ablation=false"]),
        ],
        # Exp 5: Data-Driven Bad-Case Iterations (Imbalance Losses, Label-Noise Reg, Leakage Check)
        # Controlled on CLIP-B/16 + CMAG-Net for direct apples-to-apples comparison with Exp 1 & Exp 2
        "badcase_iter": [
            ("I0_baseline_ce", "configs/clip_base_cmag.yaml", ["loss.loss_type=ce", "loss.label_smoothing=0.0", "loss.rdrop_alpha=0.0", "train.ema_decay=0.0"]),
            ("I1a_weighted_ce", "configs/clip_base_cmag.yaml", ["loss.loss_type=weighted_ce", "loss.class_weight_mode=sqrt_inv", "loss.label_smoothing=0.0", "train.ema_decay=0.0"]),
            ("I1b_focal_loss", "configs/clip_base_cmag.yaml", ["loss.loss_type=focal", "loss.focal_gamma=1.5", "loss.class_weight_mode=sqrt_inv", "loss.label_smoothing=0.0", "train.ema_decay=0.0"]),
            ("I1c_logit_adjusted", "configs/clip_base_cmag.yaml", ["loss.loss_type=logit_adj", "loss.logit_adj_tau=0.35", "loss.label_smoothing=0.0", "train.ema_decay=0.0"]),
            ("I2a_logit_adj_ls_ema", "configs/clip_base_cmag.yaml", ["loss.loss_type=logit_adj", "loss.logit_adj_tau=0.35", "loss.label_smoothing=0.05", "train.ema_decay=0.995"]),
            ("I2b_logit_adj_ls_rdrop_ema", "configs/clip_base_cmag.yaml", ["loss.loss_type=logit_adj", "loss.logit_adj_tau=0.35", "loss.label_smoothing=0.05", "loss.rdrop_alpha=0.5", "train.ema_decay=0.995", "train.batch_size=16", "train.grad_accum_steps=2"]),
            ("I3_group_kfold_leak_check", "configs/clip_base_cmag.yaml", ["data.split_type=group", "loss.loss_type=logit_adj", "loss.logit_adj_tau=0.35", "loss.label_smoothing=0.05", "train.ema_decay=0.995"]),
        ],
    }
    if Path(caption_csv).exists():
        suites["prep"].append(
            ("P4_clean_aug_plus_blip_caption", "configs/clip_base_cmag.yaml", ["data.text_mode=clean_keep_hashtag", "data.image_aug=standard", f"data.caption_csv={caption_csv}"])
        )
    return suites


def aggregate_results(runs_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for metrics_file in sorted(runs_root.glob("**/metrics.json")):
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        m = data["best_val_metrics"]
        masked = data.get("masked_modality_ablation", {})
        rows.append(
            {
                "exp_id": metrics_file.parent.name,
                "fold": data["fold"],
                "split_type": data.get("split_type", "stratified"),
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "composite": m["composite"],
                "neg_f1": m["per_class"]["negative"]["f1"],
                "neu_f1": m["per_class"]["neutral"]["f1"],
                "pos_f1": m["per_class"]["positive"]["f1"],
                "ece": m["ece"],
                "mask_img_acc": masked.get("mask_image_text_only", {}).get("accuracy"),
                "mask_txt_acc": masked.get("mask_text_image_only", {}).get("accuracy"),
                "best_epoch": data["best_epoch"],
                "elapsed_sec": data["elapsed_sec"],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(runs_root / "summary_table.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Lab 5 experiment suites.")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=["prep", "fusion", "backbones", "unimodal", "badcase_iter", "all", "summarize"],
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--force", action="store_true", help="Re-run even if metrics.json exists.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.suite == "summarize":
        df = aggregate_results(args.out_root)
        print(df.to_string(index=False) if not df.empty else "No metrics.json found yet.")
        return

    suites = get_suites()
    target_names = ["prep", "fusion", "backbones", "unimodal", "badcase_iter"] if args.suite == "all" else [args.suite]

    for sname in target_names:
        print(f"\n==================== SUITE: {sname} ====================")
        for exp_id, cfg_path, overrides in suites[sname]:
            run_dir = args.out_root / sname / exp_id
            if not args.force and (run_dir / "metrics.json").exists():
                print(f"[SKIP] {sname}/{exp_id} already completed.")
                continue
            cfg = load_config(cfg_path)
            cfg = merge_overrides(cfg, overrides + [f"exp_name={exp_id}", "train.save_checkpoint=false"])
            print(f"\n>>> Running {sname}/{exp_id} (fold={args.fold})")
            run_single_experiment(cfg, run_dir=run_dir, fold=args.fold, prefer_cuda=not args.cpu)

    df = aggregate_results(args.out_root)
    if not df.empty:
        print("\n=== Experiment Summary ===")
        print(df[["exp_id", "accuracy", "macro_f1", "neu_f1", "ece", "elapsed_sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
