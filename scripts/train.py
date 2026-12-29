"""Train & evaluate a single experiment config (with CLI dot-overrides)."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.engine.trainer import run_single_experiment
from src.utils.config import load_config, merge_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single Lab 5 experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Output directory for run artifacts.")
    parser.add_argument("--fold", type=int, default=None, help="Override CV fold index (0-4).")
    parser.add_argument("--override", action="append", default=[], help="Override config as key.subkey=val.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_overrides(cfg, args.override)
    fold = args.fold if args.fold is not None else int(cfg["data"].get("fold", 0))
    exp_name = cfg.get("exp_name", args.config.stem)
    run_dir = args.run_dir or Path("outputs/runs") / f"{exp_name}_fold{fold}"

    print(f"=== Running {exp_name} (fold={fold}) -> {run_dir} ===")
    summary = run_single_experiment(
        cfg=cfg,
        run_dir=run_dir,
        fold=fold,
        prefer_cuda=not args.cpu,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    m = summary["best_val_metrics"]
    print(
        f"DONE [{exp_name}|F{fold}] Best Ep {summary['best_epoch']} | "
        f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
        f"Weighted-F1={m['weighted_f1']:.4f} | Neutral-F1={m['per_class']['neutral']['f1']:.4f} | "
        f"Time={summary['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
