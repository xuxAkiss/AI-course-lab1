"""Package the clean Lab 5 submission bundle (strictly excluding raw data & checkpoints)."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

FORBIDDEN_SUBSTRINGS = ("data_raw", "project5.zip", "outputs/cache", "outputs/kfold", ".pt", ".pth", ".bin", ".safetensors")


def package_submission(student_id: str, student_name: str, pdf_path: Path, pred_path: Path) -> Path:
    bundle_name = f"{student_id}-{student_name}-实验五"
    out_root = Path("submission")
    stage_dir = out_root / bundle_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    code_dir = stage_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy official PDF report & validated test predictions to top-level bundle
    shutil.copy2(pdf_path, stage_dir / f"{bundle_name}.pdf")
    shutil.copy2(pred_path, stage_dir / "test_predictions.txt")

    # 2. Copy clean reproducible code & lightweight result artifacts (ZERO raw data!)
    include_files = [
        "README.md",
        "requirements.txt",
        ".gitignore",
        "outputs/eda/eda_summary.json",
        "outputs/splits/train_folds.csv",
        "outputs/splits/test_meta.csv",
        "outputs/experiments/summary_table.csv",
        "outputs/submission/ensemble_summary.json",
        "outputs/submission/test_predictions.txt",
        "report/generate_report.py",
        "report/build_pdf.py",
    ]
    include_dirs = ["src", "scripts", "configs", "tests", "outputs/figures"]

    for rel in include_files:
        src = Path(rel)
        if src.exists():
            dst = code_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for rel_dir in include_dirs:
        src_d = Path(rel_dir)
        if src_d.exists():
            for f in src_d.rglob("*"):
                if f.is_dir() or "__pycache__" in f.parts or f.suffix in (".pyc", ".pyo"):
                    continue
                dst = code_dir / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    # 3. Zip cleanly and run strict anti-raw-data audit
    zip_path = out_root / f"{bundle_name}.zip"
    if zip_path.exists():
        zip_path.unlink()

    n_files = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(stage_dir.rglob("*")):
            if f.is_file():
                arc = f.relative_to(out_root).as_posix()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in arc.lower():
                        raise RuntimeError(f"Forbidden file leaked into submission: {arc}")
                zf.write(f, arcname=arc)
                n_files += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[PASS] Packaged {zip_path} ({n_files} files, {size_mb:.2f} MB) — ZERO raw data/checkpoints included.")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package clean Lab 5 submission zip.")
    parser.add_argument("--student-id", type=str, default="10245501464")
    parser.add_argument("--student-name", type=str, default="徐健")
    parser.add_argument("--pdf", type=Path, default=Path("report/10245501464-徐健-实验五.pdf"))
    parser.add_argument("--pred", type=Path, default=Path("outputs/submission/test_predictions.txt"))
    args = parser.parse_args()
    package_submission(args.student_id, args.student_name, args.pdf, args.pred)


if __name__ == "__main__":
    main()
