"""Battery-safe CPU end-to-end smoke test covering all models, losses, K-Fold, and ensemble."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch

from src.data.preprocess import clean_text, read_text_file, split_hashtag
from src.models.backbones import DummyBackbone, DummyTokenizer
from src.models.fusion import MultimodalClassifier
from src.models.losses import MultimodalLoss, compute_class_priors, compute_class_weights
from src.utils.config import load_config, merge_overrides


def test_preprocessing() -> None:
    assert split_hashtag("WeDemandSafety4Bapuji") == "We Demand Safety 4 Bapuji"
    assert split_hashtag("PROFOUNDLOVE") == "profound love"
    assert "profound love" in clean_text("RT @user: Loved it! #PROFOUNDLOVE http://t.co/abc ???").lower()
    # Verify GB18030 decoding on a known non-UTF8 sample (guid 2020 = Japanese hashtags)
    p = Path("data_raw/project5/data/2020.txt")
    if p.exists():
        txt, enc = read_text_file(p, decode_mode="gb18030_fallback")
        assert enc == "gb18030", f"Expected gb18030, got {enc}"
        assert "廃墟" in txt, f"Expected decoded Japanese text, got {txt!r}"
    print("[PASS] Preprocessing & GB18030 decoding tests")


def test_all_fusions_and_losses() -> None:
    torch.manual_seed(42)
    bb = DummyBackbone(hidden_dim=64)
    tok = DummyTokenizer()
    batch = tok(["happy birthday love", "depressed sad anger", "[empty]", "distressed jeans"])
    imgs = torch.randn(4, 3, 64, 64)
    labels = torch.tensor([2, 0, 1, 1], dtype=torch.long)

    fusions = ["late", "concat", "bilinear", "gmu", "cross_attn", "cmag"]
    for ftype in fusions:
        model = MultimodalClassifier(bb, fusion_type=ftype, hidden_dim=64, num_heads=4, modality_dropout_p=0.2)
        model.train()
        out1 = model(batch["input_ids"], batch["attention_mask"], imgs)
        out2 = model(batch["input_ids"], batch["attention_mask"], imgs)
        assert out1.logits.shape == (4, 3), f"{ftype} logits shape mismatch"
        if ftype in ("gmu", "cmag"):
            assert out1.gate_weights is not None and out1.gate_weights.shape == (4,)

        # Test masked inference modes
        model.eval()
        for mask_m in ("mask_image", "mask_text"):
            om = model(batch["input_ids"], batch["attention_mask"], imgs, mask_modality=mask_m)
            assert om.logits.shape == (4, 3) and not torch.isnan(om.logits).any()

    # Test strict unimodal training modes
    for umode in ("text_only", "image_only"):
        model = MultimodalClassifier(bb, fusion_type="cmag", hidden_dim=64, num_heads=4, modality_mode=umode)
        out = model(batch["input_ids"], batch["attention_mask"], imgs)
        assert out.logits.shape == (4, 3)

    # Test all 4 loss types + R-Drop
    cw = compute_class_weights([0, 0, 1, 2, 2, 2], num_classes=3, mode="sqrt_inv")
    cp = compute_class_priors([0, 0, 1, 2, 2, 2], num_classes=3)
    model = MultimodalClassifier(bb, fusion_type="cmag", hidden_dim=64, num_heads=4)
    out1 = model(batch["input_ids"], batch["attention_mask"], imgs)
    out2 = model(batch["input_ids"], batch["attention_mask"], imgs)
    for ltype in ("ce", "weighted_ce", "focal", "logit_adj"):
        crit = MultimodalLoss(
            loss_type=ltype,
            label_smoothing=0.05,
            class_weights=cw,
            class_priors=cp,
            rdrop_alpha=0.5,
        )
        loss = crit(out1, labels, out2=out2)
        assert torch.isfinite(loss), f"Non-finite loss for {ltype}"
    print("[PASS] All 6 fusion heads, unimodal modes, modality masking, and 4 loss functions + R-Drop")


def test_configs_parse() -> None:
    for p in sorted(Path("configs").glob("*.yaml")):
        cfg = load_config(p)
        cfg2 = merge_overrides(cfg, ["train.epochs=1"])
        assert cfg2["train"]["epochs"] == 1
    print("[PASS] All YAML configs inherit and parse cleanly")


def test_e2e_kfold_ensemble_submission() -> None:
    tmp_root = Path("outputs/_smoke_test")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    py = sys.executable
    # Run 2-fold mini training + test inference on real data with dummy backbone (CPU)
    cmd_k = [
        py, "-m", "scripts.train_kfold",
        "--config", "configs/dummy_smoke.yaml",
        "--out-dir", str(tmp_root / "kfold_m1"),
        "--folds", "0", "1",
        "--cpu",
        "--max-train-samples", "24",
        "--max-val-samples", "16",
    ]
    subprocess.run(cmd_k, check=True)

    # Run ensemble_predict + check_submission
    pred_path = tmp_root / "smoke_test_predictions.txt"
    cmd_e = [
        py, "-m", "scripts.ensemble_predict",
        "--model-dirs", str(tmp_root / "kfold_m1"),
        "--out-pred", str(pred_path),
        "--out-report", str(tmp_root / "ens.json"),
    ]
    subprocess.run(cmd_e, check=True)

    cmd_c = [
        py, "-m", "scripts.check_submission",
        "--pred", str(pred_path),
    ]
    subprocess.run(cmd_c, check=True)

    shutil.rmtree(tmp_root)
    print("[PASS] End-to-end K-Fold -> OOF Calibration -> Test Inference -> Submission Validator")


if __name__ == "__main__":
    test_preprocessing()
    test_all_fusions_and_losses()
    test_configs_parse()
    test_e2e_kfold_ensemble_submission()
    print("\nALL BATTERY-SAFE SMOKE TESTS PASSED 100%!")
