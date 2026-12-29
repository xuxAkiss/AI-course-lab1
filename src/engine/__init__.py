"""Training and evaluation engine for Lab 5."""
from .evaluator import compute_metrics, evaluate_model, export_bad_cases
from .trainer import run_single_experiment

__all__ = ["compute_metrics", "evaluate_model", "export_bad_cases", "run_single_experiment"]
