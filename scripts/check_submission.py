"""Strict automated validator for the Lab 5 test prediction file."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

VALID_TAGS = {"positive", "neutral", "negative"}


def validate_submission(pred_path: Path, template_path: Path) -> bool:
    errors = []
    if not pred_path.exists():
        print(f"[FAIL] Prediction file not found: {pred_path}")
        return False

    raw_bytes = pred_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        errors.append("File has UTF-8 BOM; save without BOM.")

    tmpl_lines = template_path.read_text(encoding="utf-8").splitlines()
    pred_lines = pred_path.read_text(encoding="utf-8").splitlines()

    if not pred_lines or pred_lines[0].strip() != "guid,tag":
        errors.append(f"Header mismatch: expected 'guid,tag', got {pred_lines[0] if pred_lines else '<empty>'!r}")
    if len(pred_lines) != len(tmpl_lines):
        errors.append(f"Line count mismatch: expected {len(tmpl_lines)}, got {len(pred_lines)}")

    tmpl_df = pd.read_csv(template_path, dtype=str)
    pred_df = pd.read_csv(pred_path, dtype=str)

    if list(pred_df.columns) != ["guid", "tag"]:
        errors.append(f"Columns mismatch: {list(pred_df.columns)}")
    if pred_df["guid"].isna().any() or pred_df["tag"].isna().any():
        errors.append("Found NaN/empty values in guid or tag column!")
    if len(pred_df) == len(tmpl_df) and not (pred_df["guid"].str.strip() == tmpl_df["guid"].str.strip()).all():
        errors.append("GUID ordering or values do not exactly match test_without_label.txt!")

    bad_tags = set(pred_df["tag"].dropna().str.strip()) - VALID_TAGS
    if bad_tags:
        errors.append(f"Invalid label values found: {bad_tags}")

    if errors:
        print("[FAIL] Submission validation failed:")
        for e in errors:
            print(f"  - {e}")
        return False

    dist = pred_df["tag"].value_counts().to_dict()
    total = len(pred_df)
    print(f"[PASS] Submission {pred_path} is 100% valid ({total} predictions, exact GUID alignment).")
    print("       Class distribution:", {k: f"{v} ({v/total*100:.1f}%)" for k, v in dist.items()})
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Lab 5 test prediction file.")
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=Path("data_raw/project5/test_without_label.txt"))
    args = parser.parse_args()
    ok = validate_submission(args.pred, args.template)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
