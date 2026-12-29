"""Optional BLIP Image Captioning script for P4 Image-to-Text enrichment ablation."""
from __future__ import annotations

import argparse
from pathlib import Path

import src  # noqa: F401 - ensures HF_HOME points to outputs/cache/hf
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BLIP image captions for all train/test images.")
    parser.add_argument("--data-root", type=Path, default=Path("data_raw/project5"))
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/eda/blip_captions.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained(args.model_name)
    model = BlipForConditionalGeneration.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device)
    model.eval()

    train_df = pd.read_csv(args.data_root / "train.txt", dtype={"guid": str})
    test_df = pd.read_csv(args.data_root / "test_without_label.txt", dtype={"guid": str})
    guids = sorted(set(train_df["guid"].str.strip().tolist() + test_df["guid"].str.strip().tolist()), key=lambda x: int(x) if x.isdigit() else x)

    data_dir = args.data_root / "data"
    captions = []
    for i in tqdm(range(0, len(guids), args.batch_size), desc="BLIP Captioning"):
        batch_guids = guids[i : i + args.batch_size]
        imgs = [Image.open(data_dir / f"{g}.jpg").convert("RGB") for g in batch_guids]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_ids = model.generate(**inputs, max_new_tokens=28, num_beams=3)
        texts = processor.batch_decode(out_ids, skip_special_tokens=True)
        for g, t in zip(batch_guids, texts):
            captions.append({"guid": g, "caption": t.strip()})

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(captions).to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Saved {len(captions)} captions to {args.out_csv}")


if __name__ == "__main__":
    main()
