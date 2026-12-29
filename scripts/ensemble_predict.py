"""Temperature calibration, OOF-optimized multi-model ensembling, and submission generation."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from src.data.preprocess import ID2LABEL
from src.engine.evaluator import compute_metrics
from src.utils.config import save_json


def softmax_np(logits: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(logits).float()
    return F.softmax(t, dim=-1).numpy()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing OOF cross-entropy NLL."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()

    def nll(temp_arr: np.ndarray) -> float:
        t = float(np.clip(temp_arr[0], 0.25, 5.0))
        return float(F.cross_entropy(logits_t / t, labels_t).item())

    res = minimize(nll, x0=np.array([1.0]), bounds=[(0.25, 5.0)], method="L-BFGS-B")
    return float(res.x[0])


def optimize_ensemble_weights(
    oof_probs_list: List[np.ndarray],
    labels: np.ndarray,
    objective: str = "nll",
) -> np.ndarray:
    """Find non-negative simplex weights minimizing OOF NLL (robust against accuracy overfitting)."""
    m = len(oof_probs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        blend = sum(wi * p for wi, p in zip(w, oof_probs_list))
        blend = np.clip(blend, 1e-7, 1.0)
        if objective == "nll":
            return float(-np.mean(np.log(blend[np.arange(len(labels)), labels])))
        # Negative smooth accuracy + macro-f1 proxy
        return float(-np.mean(np.log(blend[np.arange(len(labels)), labels])))

    res = minimize(loss_fn, x0=np.zeros(m), method="Nelder-Mead", options={"maxiter": 500})
    w = np.exp(res.x - np.max(res.x))
    return w / w.sum()


def align_oof_by_guid(oof_entries: List[Tuple[str, np.lib.npyio.NpzFile]]) -> Tuple[List[str], np.ndarray, List[np.ndarray]]:
    """Align multiple models' OOF arrays to identical GUID ordering."""
    ref_guids = [str(g) for g in oof_entries[0][1]["guids"].tolist()]
    ref_labels = oof_entries[0][1]["labels"].astype(np.int64)
    aligned_logits = [oof_entries[0][1]["logits"]]

    for name, npz in oof_entries[1:]:
        g_list = [str(g) for g in npz["guids"].tolist()]
        idx_map = {g: i for i, g in enumerate(g_list)}
        order = [idx_map[g] for g in ref_guids]
        lbls = npz["labels"][order]
        if not np.array_equal(lbls, ref_labels):
            raise ValueError(f"Label mismatch between reference and {name}!")
        aligned_logits.append(npz["logits"][order])

    return ref_guids, ref_labels, aligned_logits


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and ensemble 5-Fold models for test prediction.")
    parser.add_argument(
        "--model-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="List of kfold output dirs containing oof_full.npz and test_preds.npz.",
    )
    parser.add_argument("--test-template", type=Path, default=Path("data_raw/project5/test_without_label.txt"))
    parser.add_argument("--out-pred", type=Path, default=Path("outputs/submission/test_predictions.txt"))
    parser.add_argument("--out-report", type=Path, default=Path("outputs/submission/ensemble_summary.json"))
    args = parser.parse_args()

    oof_entries = []
    test_entries = []
    for d in args.model_dirs:
        oof_entries.append((d.name, np.load(d / "oof_full.npz", allow_pickle=True)))
        test_entries.append((d.name, np.load(d / "test_preds.npz", allow_pickle=True)))

    ref_guids, ref_labels, aligned_oof_logits = align_oof_by_guid(oof_entries)

    # Calibrate each model via scalar temperature scaling on OOF
    temps: Dict[str, float] = {}
    oof_probs_cal: List[np.ndarray] = []
    test_probs_cal: List[np.ndarray] = []
    single_model_metrics: Dict[str, Dict] = {}

    template_df = pd.read_csv(args.test_template, dtype={"guid": str, "tag": str})
    template_guids = template_df["guid"].str.strip().tolist()

    for (name, _), oof_l, (_, test_npz) in zip(oof_entries, aligned_oof_logits, test_entries):
        t = fit_temperature(oof_l, ref_labels)
        temps[name] = round(t, 4)
        p_oof = softmax_np(oof_l / t)
        oof_probs_cal.append(p_oof)
        single_model_metrics[name] = compute_metrics(oof_l / t, ref_labels, probs=p_oof)

        # Ensure exact GUID alignment with test_without_label.txt
        tg = [str(g) for g in test_npz["guids"].tolist()]
        idx_map = {g: i for i, g in enumerate(tg)}
        order = [idx_map[g] for g in template_guids]
        test_probs_cal.append(softmax_np(test_npz["logits"][order] / t))

    weights = optimize_ensemble_weights(oof_probs_cal, ref_labels)
    ens_oof_probs = sum(w * p for w, p in zip(weights, oof_probs_cal))
    ens_test_probs = sum(w * p for w, p in zip(weights, test_probs_cal))
    ens_oof_metrics = compute_metrics(np.log(np.clip(ens_oof_probs, 1e-7, 1.0)), ref_labels, probs=ens_oof_probs)

    # Write final submission preserving exact header & GUID order
    test_pred_ids = ens_test_probs.argmax(axis=1)
    test_pred_tags = [ID2LABEL[int(i)] for i in test_pred_ids]
    out_df = pd.DataFrame({"guid": template_guids, "tag": test_pred_tags})
    args.out_pred.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_pred, index=False, encoding="utf-8", lineterminator="\n")

    dist = out_df["tag"].value_counts().to_dict()
    summary = {
        "models": [d.name for d in args.model_dirs],
        "temperatures": temps,
        "weights": {d.name: round(float(w), 4) for d, w in zip(args.model_dirs, weights)},
        "single_model_oof": single_model_metrics,
        "ensemble_oof": ens_oof_metrics,
        "test_pred_distribution": dist,
        "test_pred_ratios": {k: round(v / len(out_df), 4) for k, v in dist.items()},
        "output_file": str(args.out_pred),
    }
    save_json(summary, args.out_report)

    print("=== Ensemble Calibration & Blending Summary ===")
    for name, w in summary["weights"].items():
        sm = single_model_metrics[name]
        print(f"  {name:28s} | T={temps[name]:.3f} | w={w:.3f} | OOF Acc={sm['accuracy']:.4f} | Macro-F1={sm['macro_f1']:.4f}")
    print(
        f"  {'[ENSEMBLE]':28s} | OOF Acc={ens_oof_metrics['accuracy']:.4f} | "
        f"Macro-F1={ens_oof_metrics['macro_f1']:.4f} | ECE={ens_oof_metrics['ece']:.4f}"
    )
    print(f"  Test distribution ({len(out_df)}): {dist}")
    print(f"  Saved submission to: {args.out_pred}")


if __name__ == "__main__":
    main()
