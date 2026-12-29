"""Evaluation metrics, calibration error (ECE), inference loop, and bad-case export."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data.preprocess import ID2LABEL


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        cnt = mask.sum()
        if cnt > 0:
            ece += (cnt / max(n, 1)) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive 3-class sentiment classification metrics."""
    if probs is None:
        t = torch.from_numpy(logits).float()
        probs = F.softmax(t, dim=-1).numpy()
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    prec, rec, f1_per_cls, supp = precision_recall_fscore_support(
        labels, preds, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()
    ece = compute_ece(probs, labels)

    return {
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "composite": round(0.5 * acc + 0.5 * macro_f1, 5),
        "ece": round(ece, 5),
        "per_class": {
            ID2LABEL[i]: {
                "precision": round(float(prec[i]), 5),
                "recall": round(float(rec[i]), 5),
                "f1": round(float(f1_per_cls[i]), 5),
                "support": int(supp[i]),
            }
            for i in range(3)
        },
        "confusion_matrix": cm,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    mask_modality: str = "none",
    has_labels: bool = True,
) -> Dict[str, Any]:
    """Run evaluation or inference and return logits, probs, gate weights, and optional metrics."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_gates: List[np.ndarray] = []
    all_guids: List[str] = []
    all_texts: List[str] = []
    all_raw_texts: List[str] = []

    autocast_enabled = use_amp and device.type == "cuda"

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=autocast_enabled):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                token_type_ids=token_type_ids,
                mask_modality=mask_modality,
            )

        all_logits.append(out.logits.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())
        all_guids.extend(batch["guid"])
        all_texts.extend(batch["text"])
        all_raw_texts.extend(batch["raw_text"])
        if out.gate_weights is not None:
            all_gates.append(out.gate_weights.float().cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
    gate_weights = np.concatenate(all_gates, axis=0) if all_gates else None

    result: Dict[str, Any] = {
        "guids": all_guids,
        "texts": all_texts,
        "raw_texts": all_raw_texts,
        "logits": logits,
        "probs": probs,
        "preds": probs.argmax(axis=1),
        "labels": labels,
        "gate_weights": gate_weights,
    }
    if has_labels and (labels >= 0).all():
        result["metrics"] = compute_metrics(logits, labels, probs=probs)
    return result


def export_bad_cases(eval_out: Dict[str, Any], save_path: str | Path) -> pd.DataFrame:
    """Export all validation predictions & sorted high-confidence misclassifications."""
    probs = eval_out["probs"]
    preds = eval_out["preds"]
    labels = eval_out["labels"]
    gates = eval_out["gate_weights"]

    rows = []
    for i, guid in enumerate(eval_out["guids"]):
        y_true = int(labels[i])
        y_pred = int(preds[i])
        if y_true == y_pred:
            continue
        rows.append(
            {
                "guid": guid,
                "true_tag": ID2LABEL[y_true],
                "pred_tag": ID2LABEL[y_pred],
                "pred_conf": round(float(probs[i, y_pred]), 4),
                "true_prob": round(float(probs[i, y_true]), 4),
                "prob_neg": round(float(probs[i, 0]), 4),
                "prob_neu": round(float(probs[i, 1]), 4),
                "prob_pos": round(float(probs[i, 2]), 4),
                "text_gate_weight": round(float(gates[i]), 4) if gates is not None else np.nan,
                "text_clean": eval_out["texts"][i],
                "text_raw": eval_out["raw_texts"][i],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("pred_conf", ascending=False).reset_index(drop=True)
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return df
