# Multimodal Sentiment Analysis with CMAG-Net (Lab 5)

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2Bcu126-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-yellow.svg)](https://huggingface.co/docs/transformers)

Official implementation for **Lab 5: Multimodal Sentiment Analysis** (3-class image-text sentiment classification: `positive`, `neutral`, `negative`).

We propose **CMAG-Net (Cross-Modal Attention & Adaptive Gated Multimodal Fusion Network)**, combining natively aligned vision-language representations, fine-grained bidirectional token-patch cross-attention, sample-adaptive Gated Multimodal Units (GMU), Modality Dropout, and auxiliary unimodal supervision, evaluated under strictly controlled 5-Fold Cross-Validation.

---

## 1. Environment Setup

Tested on **Windows 11 / Python 3.11.18 / NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.6, native BF16 AMP)**.

```bash
# 1. Create and activate Conda environment (or reuse an existing CUDA PyTorch environment)
conda create -n lab5 python=3.11 -y
conda activate lab5

# 2. Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Install project dependencies
pip install -r requirements.txt
```

> **Note on Data Placement**: Per course requirements, raw data files are **not** included in this repository. Please extract the official `project5.zip` into `data_raw/project5/` so that `data_raw/project5/data/`, `data_raw/project5/train.txt`, and `data_raw/project5/test_without_label.txt` exist.

---

## 2. Repository Structure

```text
.
├── README.md                        # Project documentation & reproduction guide
├── requirements.txt                 # Reproducible Python dependencies
├── .gitignore                       # Excludes raw datasets, checkpoints, and large artifacts
├── configs/                         # Modular YAML experiment configurations
│   ├── base.yaml                    # Shared defaults (seed, optimizer, AMP, CV paths)
│   ├── clip_base_cmag.yaml          # CLIP ViT-B/16 + CMAG-Net (controlled ablation backbone)
│   ├── clip_large_cmag.yaml         # CLIP ViT-L/14 + CMAG-Net (flagship model 1)
│   ├── siglip_base_cmag.yaml        # SigLIP-Base-384 + CMAG-Net (flagship model 2)
│   ├── deberta_clipvis_cmag.yaml    # DeBERTa-v3-Base + CLIP-Vision + CMAG-Net (flagship model 3)
│   ├── roberta_vit_cmag.yaml        # RoBERTa-Base + ViT-B/16 independent dual-encoder
│   ├── bert_resnet50_cmag.yaml      # BERT-Base + ResNet-50 classic baseline
│   ├── blip_base_cmag.yaml          # BLIP ITM VLM benchmark
│   └── dummy_smoke.yaml             # Synthetic CPU backbone for instant unit tests
├── src/
│   ├── data/
│   │   ├── eda.py                   # Full dataset audit, GB18030 detection, 5-Fold split generation
│   │   ├── preprocess.py            # UTF-8/GB18030 safe reader & structured Twitter cleaner
│   │   └── dataset.py               # Lazy-loading PyTorch Dataset, image augmentations & collator
│   ├── models/
│   │   ├── backbones.py             # Unified wrappers for CLIP, SigLIP, BLIP, Dual-Encoder, ResNet
│   │   ├── fusion.py                # 6 fusion architectures: Late, Concat, Bilinear, GMU, CrossAttn, CMAG
│   │   └── losses.py                # CE, Class-Weighted CE, Focal, Logit-Adjusted CE, Aux & R-Drop
│   ├── engine/
│   │   ├── trainer.py               # BF16 AMP, gradient accumulation, EMA, early stopping, auto-masking
│   │   └── evaluator.py             # Accuracy, Macro-F1, Weighted-F1, ECE, Bad-Case export
│   └── utils/
│       ├── seed.py                  # Full deterministic RNG seeding
│       └── config.py                # Hierarchical YAML loader & CLI dot-override parser
├── scripts/
│   ├── train.py                     # Single-fold training & evaluation CLI
│   ├── train_kfold.py               # 5-Fold CV training, OOF aggregation & test inference (w/ TTA)
│   ├── run_experiments.py           # Controlled experiment suite runner (prep/fusion/backbones/unimodal/badcase)
│   ├── generate_captions.py         # Optional BLIP image captioning for P4 augmentation ablation
│   ├── ensemble_predict.py          # OOF temperature calibration, weight optimization & test prediction
│   └── check_submission.py          # Strict submission format & GUID alignment validator
├── tests/
│   └── smoke_test.py                # Fast CPU smoke test verifying all pipelines end-to-end
└── outputs/
    ├── eda/eda_summary.json         # Complete dataset audit statistics
    └── splits/train_folds.csv       # Deterministic Stratified & Group-Aware 5-Fold split indices
```

---

## 3. Complete Execution Workflow

### Step 1: Data Audit (EDA) & Deterministic 5-Fold Split Generation
```bash
python -m src.data.eda --data-root data_raw/project5
```
This audits all 4,511 labeled/unlabeled pairs (identifying the 23.5% `GB18030`-encoded texts, 5.7:1 class imbalance, 58 URL-only degenerate texts, and 122 duplicate text groups), writes `outputs/splits/train_folds.csv` (both Stratified and Group-Aware 5-Fold splits), and renders `outputs/figures/fig1_eda_overview.png`.

### Step 2: Run CPU Sanity / Smoke Tests (Optional, < 15s)
```bash
python -m tests.smoke_test
```

### Step 3: Run Controlled Ablation & Architecture Comparison Suites
All suites support automatic checkpoint/resume (already completed runs are skipped unless `--force` is passed):
```bash
# Exp 1: Preprocessing & Augmentation Ablation (P0-P3b)
python -m scripts.run_experiments --suite prep --fold 0

# Exp 2: Fair 6-Way Fusion Architecture Comparison & CMAG Component Ablations (F1-F6c)
python -m scripts.run_experiments --suite fusion --fold 0

# Exp 3: Backbone Paradigm Comparison (Dual-Encoder vs CLIP / SigLIP / BLIP)
python -m scripts.run_experiments --suite backbones --fold 0

# Exp 4: Mandatory Unimodal Ablation (Text-Only vs Image-Only vs Multimodal)
python -m scripts.run_experiments --suite unimodal --fold 0

# Exp 5: Bad-Case Driven Iterative Improvements (Imbalance Losses, Label Smoothing, R-Drop, Group-KFold)
python -m scripts.run_experiments --suite badcase_iter --fold 0

# (Optional) P4 Image-to-Text Caption Augmentation via BLIP
python -m scripts.generate_captions
python -m scripts.run_experiments --suite prep --fold 0

# Print consolidated experiment summary table
python -m scripts.run_experiments --suite summarize
```

### Step 4: Full 5-Fold Cross-Validation & Diverse Model Ensembling
```bash
python -m scripts.train_kfold --config configs/clip_large_cmag.yaml --resume
python -m scripts.train_kfold --config configs/siglip_base_cmag.yaml --resume
python -m scripts.train_kfold --config configs/deberta_clipvis_cmag.yaml --resume

# OOF Temperature Calibration, Optimal Weight Blending & Test Prediction
python -m scripts.ensemble_predict \
    --model-dirs outputs/kfold/clip_large_cmag outputs/kfold/siglip_base_cmag outputs/kfold/deberta_clipvis_cmag \
    --out-pred outputs/submission/test_predictions.txt

# Validate Submission Format (exact 511 GUIDs, header, no NaN/null)
python -m scripts.check_submission --pred outputs/submission/test_predictions.txt
```

---

## 4. Key Experimental Results

All ablation & architecture comparisons are strictly controlled on Fold-0 (`N=800`, identical seed=42 & preprocessing), followed by full 5-Fold Cross-Validation (`N=4,000` OOF) for final test inference.

### 4.1 Mandatory Unimodal vs. Multimodal Ablation (Same Backbone)

| Backbone | Input Modality | Val Acc | Macro-F1 | Weighted-F1 | Neutral-F1 | Gain vs. Best Unimodal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CLIP-ViT-B/16** | Text-Only (`U1`) | 72.75% | 60.41% | 70.86% | 38.02% | Baseline |
| **CLIP-ViT-B/16** | Image-Only (`U2`) | 73.25% | 61.67% | 72.15% | 37.68% | Baseline |
| **CLIP-ViT-B/16** | **Multimodal CMAG-Net (`P3`)** | **77.50%** | **66.69%** | **76.55%** | **44.14%** | **+4.25% Acc / +5.02% F1** |
| **CLIP-ViT-L/14** | Text-Only (`U3`) | 71.88% | 60.45% | 70.72% | 37.88% | Baseline |
| **CLIP-ViT-L/14** | Image-Only (`U4`) | 74.00% | 62.42% | 72.81% | 37.76% | Baseline |
| **CLIP-ViT-L/14** | **Multimodal CMAG-Net (`B6`)** | **77.38%** | **65.73%** | **76.52%** | **40.00%** | **+3.38% Acc / +3.31% F1** |

### 4.2 Controlled Fusion Architecture Comparison (Identical `CLIP-ViT-B/16`)

| Fusion Architecture | Val Acc | Macro-F1 | Neutral-F1 | Image-Only Masked Acc | ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Late Decision Fusion (`F1`) | 77.38% | 64.40% | 36.67% | 73.88% | 0.1335 |
| Early/Mid Concat MLP (`F2`) | 76.25% | 63.83% | 37.88% | 72.13% | 0.0878 |
| Bilinear Interaction (`F3`) | 76.25% | 62.74% | 32.56% | 72.75% | 0.0922 |
| GMU Only (`F4`) | 76.13% | 64.64% | 41.10% | 71.50% | 0.0876 |
| Cross-Attention Only (`F5`) | 75.63% | 64.11% | 38.67% | 67.50% | 0.1253 |
| **CMAG-Net (Ours, `F6` / `P3`)** | **77.13% / 77.50%** | **65.19% / 66.69%** | **40.60% / 44.14%** | **72.88% / 72.38%** | **0.0589** |

### 4.3 Backbone Paradigms & Data-Driven Bad-Case Iterations

- **Backbone Paradigm Leap**: Upgrading vision encoders from ImageNet (`BERT+ResNet50`: 74.50% Acc / 62.00% image-only; `RoBERTa+ViT-B`: 73.63% Acc / 63.50% image-only) to vision-language aligned encoders (`CLIP-ViT-L/14`: **77.38%** / 73.13% image-only; `SigLIP-384`: 76.38% / **74.63%** image-only, ECE=0.0327) yields **+10%–12.6% vision-only gain** on meme/social imagery.
- **Bad-Case Iterative Progression** (`CLIP-ViT-B/16`): Raw CE (`76.00% / 64.13% / ECE 0.1818`) → +Logit-Adj (`76.25% / 64.79%`) → +LS+EMA (`76.50% / 66.32% / ECE 0.0599`) → **+R-Drop (`76.75% / 66.96% / Neutral-F1 44.44% / ECE 0.0431`)**; verified leak-free on strict `StratifiedGroupKFold` (`76.88% / 67.65% / Neutral-F1 48.78%`).

### 4.4 Full 5-Fold Cross-Validation & 10-Model Calibrated Ensemble (`N=4,000` OOF)

| 5-Fold Model / Ensemble | 5-Fold Mean ± Std | Full OOF Acc | Full OOF Macro-F1 | Weighted-F1 | ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CLIP-ViT-B/16 + CMAG-Net` (Logit-Adj τ=0.20) | 76.95% ± 0.70% | 76.95% | 67.14% | 76.53% | 0.0456 |
| `CLIP-ViT-L/14 + CMAG-Net` (Top-6 Freeze, CE+LS) | 77.68% ± 0.60% | 77.68% | 66.72% | 76.90% | 0.0442 |
| **10-Model Calibrated Ensemble (`w = 0.483 / 0.517`)** | — | **78.23%** | **67.73%** | **77.50%** | **0.0220** |

---

## 5. References & Acknowledgments

### Academic Papers
1. **CLIP**: Radford, A., et al. *"Learning Transferable Visual Models From Natural Language Supervision."* ICML 2021.
2. **SigLIP**: Zhai, X., et al. *"Sigmoid Loss for Language Image Pre-Training."* ICCV 2023.
3. **BLIP**: Li, J., et al. *"BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation."* ICML 2022.
4. **DeBERTa-v3**: He, P., Gao, J., & Chen, W. *"DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing."* ICLR 2023.
5. **GMU**: Arevalo, J., Solorio, T., Montes-y-Gómez, M., & González, F. A. *"Gated Multimodal Units for Information Fusion."* ICLR Workshop 2017.
6. **Logit Adjustment**: Menon, A. K., et al. *"Long-Tail Learning via Logit Adjustment."* ICLR 2021.
7. **Focal Loss**: Lin, T.-Y., et al. *"Focal Loss for Dense Object Detection."* ICCV 2017.
8. **R-Drop**: Wu, L., et al. *"R-Drop: Regularized Dropout for Neural Networks."* NeurIPS 2021.
9. **MVSA Dataset**: Niu, T., Zhu, S., Pang, L., & El Saddik, A. *"Sentiment Analysis on Multi-View Social Data."* MMM 2016.

### Open-Source Repositories Referenced
- [HuggingFace Transformers](https://github.com/huggingface/transformers) — Pretrained CLIP, SigLIP, BLIP, DeBERTa-v3, RoBERTa, and ViT model implementations.
- [PyTorch & Torchvision](https://github.com/pytorch/pytorch) — Deep learning framework, BF16 AMP, and ResNet backbones.
- [RecklessRonan/GloGNN](https://github.com/RecklessRonan/GloGNN) — README structure and documentation style reference.
