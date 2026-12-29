"""Complete training engine with BF16 AMP, EMA, backbone warmup, and automatic ablations."""
from __future__ import annotations

import copy
import gc
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.data.dataset import (
    MultimodalCollator,
    MultimodalSentimentDataset,
    build_image_transform,
    load_caption_map,
    load_fold_dataframes,
)
from src.engine.evaluator import evaluate_model, export_bad_cases
from src.models.backbones import apply_partial_freezing, build_backbone_and_processors
from src.models.fusion import MultimodalClassifier
from src.models.losses import MultimodalLoss, compute_class_priors, compute_class_weights
from src.utils.config import save_json
from src.utils.seed import get_device, seed_everything


class ModelEMA:
    """Exponential Moving Average wrapper for smoother generalization on noisy labels."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()
        }
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        state = model.state_dict()
        for k, v in self.shadow.items():
            self.backup[k] = state[k].detach().clone()
            state[k].copy_(v)

    def restore(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.backup.items():
            state[k].copy_(v)
        self.backup = {}


def set_params_trainable(params: list[nn.Parameter], trainable: bool) -> None:
    for p in params:
        p.requires_grad = trainable


def run_single_experiment(
    cfg: Dict[str, Any],
    run_dir: str | Path,
    fold: Optional[int] = None,
    prefer_cuda: bool = True,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Train and evaluate a single experiment configuration on one CV fold."""
    t_start = time.time()
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = get_device(prefer_cuda=prefer_cuda)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    loss_cfg = cfg.get("loss", {})

    active_fold = int(fold if fold is not None else data_cfg.get("fold", 0))
    split_type = data_cfg.get("split_type", "stratified")
    train_df, val_df = load_fold_dataframes(
        data_cfg["splits_csv"], fold=active_fold, split_type=split_type
    )
    if max_train_samples:
        train_df = train_df.head(max_train_samples).reset_index(drop=True)
    if max_val_samples:
        val_df = val_df.head(max_val_samples).reset_index(drop=True)

    # Build backbone & processors
    backbone, tokenizer, img_meta = build_backbone_and_processors(model_cfg)
    if model_cfg.get("gradient_checkpointing", False):
        backbone.set_gradient_checkpointing(True)
    freeze_stats = apply_partial_freezing(
        backbone,
        unfreeze_last_n_text=model_cfg.get("unfreeze_last_n_text"),
        unfreeze_last_n_vision=model_cfg.get("unfreeze_last_n_vision"),
    )
    if freeze_stats["trainable"] < freeze_stats["total"]:
        print(
            f"  [Partial Freeze] Backbone trainable: "
            f"{freeze_stats['trainable']/1e6:.1f}M / {freeze_stats['total']/1e6:.1f}M params"
        )

    max_length = int(model_cfg.get("max_length", img_meta["default_max_length"]))
    image_size = int(model_cfg.get("image_size", img_meta["image_size"]))

    train_tf = build_image_transform(
        image_size=image_size,
        mean=img_meta["mean"],
        std=img_meta["std"],
        aug_level=data_cfg.get("image_aug", "standard"),
        is_train=True,
        do_center_crop=img_meta["do_center_crop"],
    )
    val_tf = build_image_transform(
        image_size=image_size,
        mean=img_meta["mean"],
        std=img_meta["std"],
        aug_level="none",
        is_train=False,
        do_center_crop=img_meta["do_center_crop"],
    )

    caption_map = load_caption_map(data_cfg.get("caption_csv"))
    text_mode = data_cfg.get("text_mode", "clean_keep_hashtag")
    data_dir = Path(data_cfg["data_dir"])

    train_ds = MultimodalSentimentDataset(
        train_df, data_dir=data_dir, image_transform=train_tf, text_mode=text_mode, caption_map=caption_map
    )
    val_ds = MultimodalSentimentDataset(
        val_df, data_dir=data_dir, image_transform=val_tf, text_mode=text_mode, caption_map=caption_map
    )

    collator = MultimodalCollator(tokenizer, max_length=max_length)
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = device.type == "cuda"
    batch_size = int(train_cfg.get("batch_size", 16))
    eval_batch_size = int(train_cfg.get("eval_batch_size", max(batch_size * 2, 32)))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=collator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=collator,
    )

    # Assemble classifier
    model = MultimodalClassifier(
        backbone=backbone,
        fusion_type=model_cfg.get("fusion_type", "cmag"),
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
        num_classes=3,
        num_heads=int(model_cfg.get("num_heads", 8)),
        num_cross_layers=int(model_cfg.get("num_cross_layers", 1)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        modality_mode=model_cfg.get("modality_mode", "multimodal"),
        modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.15)),
        use_cross_attn=bool(model_cfg.get("use_cross_attn", True)),
        use_gmu=bool(model_cfg.get("use_gmu", True)),
        use_aux_heads=bool(model_cfg.get("use_aux_heads", True)),
    ).to(device)

    # Loss setup
    class_weights = None
    if loss_cfg.get("loss_type", "ce") in ("weighted_ce", "focal") and loss_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(
            train_ds.labels, num_classes=3, mode=loss_cfg.get("class_weight_mode", "sqrt_inv")
        ).to(device)
    class_priors = compute_class_priors(train_ds.labels, num_classes=3).to(device)

    criterion = MultimodalLoss(
        loss_type=loss_cfg.get("loss_type", "ce"),
        label_smoothing=float(loss_cfg.get("label_smoothing", 0.0)),
        class_weights=class_weights,
        class_priors=class_priors,
        focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        logit_adj_tau=float(loss_cfg.get("logit_adj_tau", 0.5)),
        aux_text_weight=float(loss_cfg.get("aux_text_weight", 0.2)),
        aux_image_weight=float(loss_cfg.get("aux_image_weight", 0.2)),
        rdrop_alpha=float(loss_cfg.get("rdrop_alpha", 0.0)),
    ).to(device)

    # Optimizer & Cosine Scheduler
    epochs = int(train_cfg.get("epochs", 8))
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    backbone_lr = float(train_cfg.get("backbone_lr", 1.5e-5))
    head_lr = float(train_cfg.get("head_lr", 2.0e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    freeze_bb_epochs = int(train_cfg.get("freeze_backbone_epochs", 0))
    select_metric = train_cfg.get("select_metric", "composite")  # 'accuracy', 'macro_f1', or 'composite'
    patience = int(train_cfg.get("patience", 4))
    save_ckpt = bool(train_cfg.get("save_checkpoint", True))
    use_rdrop = float(loss_cfg.get("rdrop_alpha", 0.0)) > 0.0

    param_groups = model.get_param_groups(backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay)
    trainable_bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(steps_per_epoch * epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    # AMP precision setup (BF16 native on RTX 4060 Ada Lovelace)
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_pref = train_cfg.get("amp_dtype", "bf16")
    if use_amp and amp_pref == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    elif use_amp:
        amp_dtype = torch.float16
        use_scaler = True
    else:
        amp_dtype = torch.float32
        use_scaler = False
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    history = []
    best_score = -1.0
    best_epoch = -1
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_val_out: Optional[Dict[str, Any]] = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        if freeze_bb_epochs > 0:
            set_params_trainable(trainable_bb_params, trainable=(epoch > freeze_bb_epochs))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"[{cfg.get('exp_name', 'exp')}|F{active_fold}] Ep {epoch}/{epochs}",
            leave=False,
            disable=bool(train_cfg.get("quiet", False)),
        )
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out1 = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    token_type_ids=token_type_ids,
                )
                out2 = None
                if use_rdrop:
                    out2 = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        token_type_ids=token_type_ids,
                    )
                loss = criterion(out1, labels, out2=out2) / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

        train_loss = running_loss / max(n_batches, 1)

        # Evaluate (using EMA weights if enabled)
        if ema is not None:
            ema.apply_shadow(model)
        val_out = evaluate_model(model, val_loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
        if ema is not None:
            ema.restore(model)

        val_metrics = val_out["metrics"]
        score = float(val_metrics[select_metric])
        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_composite": val_metrics["composite"],
            "val_ece": val_metrics["ece"],
            "neutral_f1": val_metrics["per_class"]["neutral"]["f1"],
        }
        history.append(epoch_rec)
        print(
            f"  Ep {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"acc={val_metrics['accuracy']:.4f} | macro_f1={val_metrics['macro_f1']:.4f} | "
            f"neu_f1={epoch_rec['neutral_f1']:.4f}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_out = val_out
            no_improve = 0
            if ema is not None:
                ema.apply_shadow(model)
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ema is not None:
                ema.restore(model)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                break

    # Restore best state for Perspective-B modality masking evaluation & saving
    assert best_state_cpu is not None and best_val_out is not None
    model.load_state_dict(best_state_cpu)

    masked_eval: Dict[str, Any] = {}
    if model.modality_mode == "multimodal" and bool(train_cfg.get("run_masked_ablation", True)):
        txt_only_masked = evaluate_model(
            model, val_loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype, mask_modality="mask_image"
        )
        img_only_masked = evaluate_model(
            model, val_loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype, mask_modality="mask_text"
        )
        masked_eval = {
            "mask_image_text_only": txt_only_masked["metrics"],
            "mask_text_image_only": img_only_masked["metrics"],
        }

    # Save artifacts
    if save_ckpt:
        torch.save(
            {"state_dict": best_state_cpu, "config": cfg, "fold": active_fold, "best_epoch": best_epoch},
            out_dir / "best_model.pt",
        )

    np.savez_compressed(
        out_dir / "val_oof.npz",
        guids=np.array(best_val_out["guids"]),
        logits=best_val_out["logits"],
        probs=best_val_out["probs"],
        labels=best_val_out["labels"],
        gate_weights=(
            best_val_out["gate_weights"]
            if best_val_out["gate_weights"] is not None
            else np.array([], dtype=np.float32)
        ),
    )
    export_bad_cases(best_val_out, out_dir / "bad_cases.csv")

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "exp_name": cfg.get("exp_name", out_dir.name),
        "fold": active_fold,
        "split_type": split_type,
        "seed": seed,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "best_epoch": best_epoch,
        "select_metric": select_metric,
        "elapsed_sec": elapsed,
        "n_params_total": int(sum(p.numel() for p in model.parameters())),
        "n_params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "best_val_metrics": best_val_out["metrics"],
        "masked_modality_ablation": masked_eval,
        "config": cfg,
    }
    save_json(summary, out_dir / "metrics.json")
    save_json(history, out_dir / "history.json")

    # Release GPU memory aggressively before next experiment
    del model, backbone, optimizer, scheduler, best_state_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
