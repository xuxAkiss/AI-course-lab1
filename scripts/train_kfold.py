"""Full 5-Fold Cross-Validation training + OOF aggregation + Test-set inference (with optional TTA)."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import (
    MultimodalCollator,
    MultimodalSentimentDataset,
    build_image_transform,
    load_caption_map,
)
from src.engine.evaluator import compute_metrics, evaluate_model, export_bad_cases
from src.engine.trainer import run_single_experiment
from src.models.backbones import build_backbone_and_processors
from src.models.fusion import MultimodalClassifier
from src.utils.config import load_config, merge_overrides, save_json
from src.utils.seed import get_device, seed_everything


def predict_test_with_checkpoint(
    cfg: Dict[str, Any],
    ckpt_path: Path,
    test_df: pd.DataFrame,
    device: torch.device,
    use_tta_hflip: bool = False,
) -> Dict[str, Any]:
    """Load saved checkpoint and produce test logits (optionally averaged with hflip TTA)."""
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]

    backbone, tokenizer, img_meta = build_backbone_and_processors(model_cfg)
    max_length = int(model_cfg.get("max_length", img_meta["default_max_length"]))
    image_size = int(model_cfg.get("image_size", img_meta["image_size"]))

    model = MultimodalClassifier(
        backbone=backbone,
        fusion_type=model_cfg.get("fusion_type", "cmag"),
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
        num_classes=3,
        num_heads=int(model_cfg.get("num_heads", 8)),
        num_cross_layers=int(model_cfg.get("num_cross_layers", 1)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        modality_mode=model_cfg.get("modality_mode", "multimodal"),
        modality_dropout_p=0.0,
        use_cross_attn=bool(model_cfg.get("use_cross_attn", True)),
        use_gmu=bool(model_cfg.get("use_gmu", True)),
        use_aux_heads=bool(model_cfg.get("use_aux_heads", True)),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    caption_map = load_caption_map(data_cfg.get("caption_csv"))
    collator = MultimodalCollator(tokenizer, max_length=max_length)
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def run_pass(hflip: bool) -> Dict[str, Any]:
        tf = build_image_transform(
            image_size=image_size,
            mean=img_meta["mean"],
            std=img_meta["std"],
            aug_level="none",
            is_train=False,
            do_center_crop=img_meta["do_center_crop"],
            hflip_eval=hflip,
        )
        ds = MultimodalSentimentDataset(
            test_df,
            data_dir=data_cfg["data_dir"],
            image_transform=tf,
            text_mode=data_cfg.get("text_mode", "clean_keep_hashtag"),
            caption_map=caption_map,
            is_test=True,
        )
        loader = DataLoader(
            ds,
            batch_size=int(train_cfg.get("eval_batch_size", 32)),
            shuffle=False,
            num_workers=int(data_cfg.get("num_workers", 2)),
            pin_memory=(device.type == "cuda"),
            collate_fn=collator,
        )
        return evaluate_model(model, loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype, has_labels=False)

    out_orig = run_pass(hflip=False)
    logits = out_orig["logits"]
    if use_tta_hflip:
        out_flip = run_pass(hflip=True)
        logits = 0.5 * (logits + out_flip["logits"])

    del model, backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "guids": out_orig["guids"],
        "logits": logits,
        "gate_weights": out_orig["gate_weights"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-Fold CV training and test inference.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--tta-hflip", action="store_true", help="Average original + hflip logits at test time.")
    parser.add_argument("--resume", action="store_true", help="Skip folds that already have val_oof.npz & best_model.pt.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_overrides(cfg, args.override)
    cfg["train"]["save_checkpoint"] = True
    exp_name = cfg.get("exp_name", args.config.stem)
    out_dir = args.out_dir or (Path("outputs/kfold") / exp_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(prefer_cuda=not args.cpu)
    test_df = pd.read_csv(cfg["data"]["test_txt"], dtype={"guid": str, "tag": str})

    fold_summaries: List[Dict[str, Any]] = []
    oof_guids: List[str] = []
    oof_logits_list: List[np.ndarray] = []
    oof_labels_list: List[np.ndarray] = []
    oof_gates_list: List[np.ndarray] = []
    test_logits_folds: List[np.ndarray] = []

    for f in args.folds:
        fold_dir = out_dir / f"fold{f}"
        ckpt_path = fold_dir / "best_model.pt"
        oof_path = fold_dir / "val_oof.npz"
        metrics_path = fold_dir / "metrics.json"

        if args.resume and ckpt_path.exists() and oof_path.exists() and metrics_path.exists():
            print(f"[RESUME] Skipping training for {exp_name} fold {f} (found existing artifacts).")
            import json
            summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            fold_cfg = merge_overrides(cfg, [f"seed={int(cfg.get('seed', 42)) + f}"])
            summary = run_single_experiment(
                cfg=fold_cfg,
                run_dir=fold_dir,
                fold=f,
                prefer_cuda=not args.cpu,
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
            )
        fold_summaries.append(summary)

        oof_npz = np.load(oof_path, allow_pickle=True)
        oof_guids.extend([str(g) for g in oof_npz["guids"].tolist()])
        oof_logits_list.append(oof_npz["logits"])
        oof_labels_list.append(oof_npz["labels"])
        if oof_npz["gate_weights"].size > 0:
            oof_gates_list.append(oof_npz["gate_weights"])

        # Predict on test set using this fold's best checkpoint
        print(f"  Running test-set inference for {exp_name} fold {f} (tta_hflip={args.tta_hflip})...")
        seed_everything(int(cfg.get("seed", 42)) + f)
        test_out = predict_test_with_checkpoint(cfg, ckpt_path, test_df, device=device, use_tta_hflip=args.tta_hflip)
        np.save(fold_dir / "test_logits.npy", test_out["logits"])
        test_logits_folds.append(test_out["logits"])

    # Aggregate full OOF
    full_oof_logits = np.concatenate(oof_logits_list, axis=0)
    full_oof_labels = np.concatenate(oof_labels_list, axis=0)
    full_oof_probs = F.softmax(torch.from_numpy(full_oof_logits), dim=-1).numpy()
    full_oof_metrics = compute_metrics(full_oof_logits, full_oof_labels, probs=full_oof_probs)

    mean_test_logits = np.mean(np.stack(test_logits_folds, axis=0), axis=0)
    mean_test_probs = F.softmax(torch.from_numpy(mean_test_logits), dim=-1).numpy()

    np.savez_compressed(
        out_dir / "oof_full.npz",
        guids=np.array(oof_guids),
        logits=full_oof_logits,
        probs=full_oof_probs,
        labels=full_oof_labels,
        gate_weights=np.concatenate(oof_gates_list, axis=0) if oof_gates_list else np.array([], dtype=np.float32),
    )
    np.savez_compressed(
        out_dir / "test_preds.npz",
        guids=np.array(test_df["guid"].astype(str).str.strip().tolist()),
        logits=mean_test_logits,
        probs=mean_test_probs,
    )

    fold_accs = [s["best_val_metrics"]["accuracy"] for s in fold_summaries]
    fold_f1s = [s["best_val_metrics"]["macro_f1"] for s in fold_summaries]
    agg_summary = {
        "exp_name": exp_name,
        "folds": args.folds,
        "tta_hflip": args.tta_hflip,
        "oof_metrics": full_oof_metrics,
        "fold_acc_mean": round(float(np.mean(fold_accs)), 5),
        "fold_acc_std": round(float(np.std(fold_accs)), 5),
        "fold_macro_f1_mean": round(float(np.mean(fold_f1s)), 5),
        "fold_macro_f1_std": round(float(np.std(fold_f1s)), 5),
        "per_fold_metrics": [s["best_val_metrics"] for s in fold_summaries],
    }
    save_json(agg_summary, out_dir / "kfold_summary.json")
    print(
        f"\n=== 5-FOLD COMPLETE [{exp_name}] ===\n"
        f"  OOF Acc:      {full_oof_metrics['accuracy']:.4f} (fold mean {agg_summary['fold_acc_mean']:.4f} +/- {agg_summary['fold_acc_std']:.4f})\n"
        f"  OOF Macro-F1: {full_oof_metrics['macro_f1']:.4f} (fold mean {agg_summary['fold_macro_f1_mean']:.4f} +/- {agg_summary['fold_macro_f1_std']:.4f})\n"
        f"  Neutral F1:   {full_oof_metrics['per_class']['neutral']['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
