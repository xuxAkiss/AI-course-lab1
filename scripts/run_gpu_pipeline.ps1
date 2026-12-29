# One-click GPU execution pipeline for Lab 5 (run once plugged into AC power!)
# Automatically sets local HuggingFace proxy, uses the `lab3` Conda environment,
# and supports full checkpoint/resume if paused at any stage.

$ErrorActionPreference = "Stop"
$PY = "D:\miniconda3\envs\lab3\python.exe"

# Route HuggingFace downloads through local proxy
$env:HTTP_PROXY = "http://127.0.0.1:7897"
$env:HTTPS_PROXY = "http://127.0.0.1:7897"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"

Write-Host "=== [0/6] Ensuring sentencepiece is installed for SigLIP / DeBERTa-v3 ===" -ForegroundColor Cyan
& $PY -c "import sentencepiece" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $PY -m pip install sentencepiece
}

Write-Host "=== [1/6] Exp 1: Preprocessing & Augmentation Ablation (Fold 0) ===" -ForegroundColor Cyan
& $PY -m scripts.run_experiments --suite prep --fold 0

Write-Host "=== [2/6] Exp 2: Controlled 6-Way Fusion Comparison & CMAG Ablations (Fold 0) ===" -ForegroundColor Cyan
& $PY -m scripts.run_experiments --suite fusion --fold 0

Write-Host "=== [3/6] Exp 3 & 4: Backbone Paradigm Comparison & Mandatory Unimodal Ablations ===" -ForegroundColor Cyan
& $PY -m scripts.run_experiments --suite backbones --fold 0
& $PY -m scripts.run_experiments --suite unimodal --fold 0

Write-Host "=== [4/6] Exp 5: Bad-Case Driven Iterative Improvements ===" -ForegroundColor Cyan
& $PY -m scripts.run_experiments --suite badcase_iter --fold 0

Write-Host "=== [5/6] Full 5-Fold Cross-Validation for Top 3 Diverse Flagship Architectures ===" -ForegroundColor Cyan
& $PY -m scripts.train_kfold --config configs/clip_large_cmag.yaml --resume --tta-hflip
& $PY -m scripts.train_kfold --config configs/siglip_base_cmag.yaml --resume --tta-hflip
& $PY -m scripts.train_kfold --config configs/deberta_clipvis_cmag.yaml --resume --tta-hflip

Write-Host "=== [6/6] OOF Calibration, Diverse Ensembling, Submission Verification & Figures ===" -ForegroundColor Cyan
& $PY -m scripts.ensemble_predict `
    --model-dirs outputs/kfold/clip_large_cmag outputs/kfold/siglip_base_cmag outputs/kfold/deberta_clipvis_cmag `
    --out-pred outputs/submission/test_predictions.txt `
    --out-report outputs/submission/ensemble_summary.json

& $PY -m scripts.check_submission --pred outputs/submission/test_predictions.txt
& $PY -m scripts.make_figures
& $PY -m scripts.run_experiments --suite summarize

Write-Host "ALL GPU EXPERIMENTS, ENSEMBLING, AND FIGURES COMPLETE!" -ForegroundColor Green
