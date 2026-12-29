"""PyTorch Dataset, image augmentation builders, and dynamic batch collator for Lab 5."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.preprocess import LABEL2ID, clean_text, read_text_file

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _parse_image_size(cfg_obj: Any, default: int = 224) -> Optional[int]:
    """Handle int, dict, Mapping, or transformers 5.x SizeDict cleanly."""
    if cfg_obj is None:
        return None
    if isinstance(cfg_obj, (int, float)):
        return int(cfg_obj)
    # Try mapping-style access first (works for dict & SizeDict)
    for key in ("height", "shortest_edge", "width"):
        if hasattr(cfg_obj, "get"):
            val = cfg_obj.get(key)
            if val is not None:
                return int(val)
        val = getattr(cfg_obj, key, None)
        if val is not None:
            return int(val)
    return default


def extract_image_norm_params(image_processor: Any) -> Tuple[int, List[float], List[float], bool]:
    """Read (image_size, mean, std, do_center_crop) from a HuggingFace image processor."""
    crop_cfg = getattr(image_processor, "crop_size", None)
    size_cfg = getattr(image_processor, "size", 224)
    img_size = _parse_image_size(crop_cfg) or _parse_image_size(size_cfg) or 224

    mean = [float(x) for x in getattr(image_processor, "image_mean", [0.485, 0.456, 0.406])]
    std = [float(x) for x in getattr(image_processor, "image_std", [0.229, 0.224, 0.225])]
    do_center_crop = bool(getattr(image_processor, "do_center_crop", True))
    return img_size, mean, std, do_center_crop


def build_image_transform(
    image_size: int = 224,
    mean: Sequence[float] = (0.48145466, 0.4578275, 0.40821073),
    std: Sequence[float] = (0.26862954, 0.26130258, 0.27577711),
    aug_level: str = "standard",
    is_train: bool = True,
    do_center_crop: bool = True,
    hflip_eval: bool = False,
) -> transforms.Compose:
    """Build train or eval image transform pipeline.

    Note: ColorJitter is intentionally mild so emotional color tone (warm/bright vs dark)
    is preserved rather than destroyed.
    """
    ops: List[Callable] = []
    if is_train and aug_level != "none":
        if aug_level == "standard":
            ops.extend(
                [
                    transforms.RandomResizedCrop(
                        image_size,
                        scale=(0.82, 1.0),
                        ratio=(0.85, 1.18),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                ]
            )
        elif aug_level == "strong":
            ops.extend(
                [
                    transforms.RandomResizedCrop(
                        image_size,
                        scale=(0.75, 1.0),
                        ratio=(0.80, 1.25),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(degrees=8, translate=(0.04, 0.04)),
                    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.18, hue=0.04),
                ]
            )
        else:
            raise ValueError(f"Unknown image aug_level: {aug_level}")
    else:
        if do_center_crop:
            ops.extend(
                [
                    transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(image_size),
                ]
            )
        else:
            ops.append(
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                )
            )
        if hflip_eval:
            ops.append(transforms.RandomHorizontalFlip(p=1.0))

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=list(mean), std=list(std))])

    if is_train and aug_level == "strong":
        ops.append(transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3)))

    return transforms.Compose(ops)


class MultimodalSentimentDataset(Dataset):
    """Lazy-loading multimodal dataset (keeps Windows RAM footprint minimal)."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: str | Path,
        image_transform: Callable,
        text_mode: str = "clean_keep_hashtag",
        caption_map: Optional[Dict[str, str]] = None,
        is_test: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.image_transform = image_transform
        self.text_mode = text_mode
        self.decode_mode = "utf8_ignore" if text_mode == "raw_ignore" else "gb18030_fallback"
        self.caption_map = caption_map or {}
        self.is_test = is_test

        # Pre-read lightweight texts (~400 KB total) for fast iteration while lazy-loading images
        self.guids: List[str] = self.df["guid"].astype(str).str.strip().tolist()
        self.labels: List[int] = (
            [-1] * len(self.guids)
            if is_test
            else [int(LABEL2ID[str(t).strip()]) for t in self.df["tag"].tolist()]
        )
        self.texts: List[str] = []
        self.raw_texts: List[str] = []
        for g in self.guids:
            raw, _ = read_text_file(self.data_dir / f"{g}.txt", decode_mode=self.decode_mode)
            cleaned = clean_text(raw, mode=self.text_mode)
            if g in self.caption_map and self.caption_map[g]:
                cleaned = f"{cleaned} | Image: {self.caption_map[g]}"
            self.raw_texts.append(raw.strip())
            self.texts.append(cleaned)

    def __len__(self) -> int:
        return len(self.guids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        guid = self.guids[idx]
        img_path = self.data_dir / f"{guid}.jpg"
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            pixel_values = self.image_transform(im)

        return {
            "guid": guid,
            "text": self.texts[idx],
            "raw_text": self.raw_texts[idx],
            "pixel_values": pixel_values,
            "label": self.labels[idx],
        }


class MultimodalCollator:
    """Dynamic padding collator wrapping any HuggingFace tokenizer (or dummy tokenizer for tests)."""

    def __init__(self, tokenizer: Any, max_length: int = 77) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [item["text"] for item in batch]
        tok_out = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

        out: Dict[str, Any] = {
            "guid": [item["guid"] for item in batch],
            "text": texts,
            "raw_text": [item["raw_text"] for item in batch],
            "input_ids": tok_out["input_ids"],
            "attention_mask": tok_out["attention_mask"],
            "pixel_values": pixel_values,
            "labels": labels,
        }
        if "token_type_ids" in tok_out:
            out["token_type_ids"] = tok_out["token_type_ids"]
        return out


def load_fold_dataframes(
    splits_csv: str | Path,
    fold: int = 0,
    split_type: str = "stratified",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, val_df) for a given fold from outputs/splits/train_folds.csv."""
    df = pd.read_csv(splits_csv, dtype={"guid": str, "tag": str})
    col = "group_fold" if split_type == "group" else "fold"
    train_df = df[df[col] != fold].reset_index(drop=True)
    val_df = df[df[col] == fold].reset_index(drop=True)
    return train_df, val_df


def load_caption_map(caption_csv: Optional[str | Path]) -> Dict[str, str]:
    """Optional caption CSV with columns `guid,caption`."""
    if not caption_csv:
        return {}
    p = Path(caption_csv)
    if not p.exists():
        raise FileNotFoundError(f"Caption file not found: {p}")
    cdf = pd.read_csv(p, dtype={"guid": str, "caption": str})
    return dict(zip(cdf["guid"].str.strip(), cdf["caption"].fillna("").str.strip()))
