"""Pre-download all HuggingFace and Torchvision weights into local D:\ workspace cache.

Once downloaded, all training and evaluation runs work 100% offline with zero network dependency.
"""
from __future__ import annotations

import os
from pathlib import Path

CACHE_ROOT = Path("outputs/cache").resolve()
HF_CACHE = CACHE_ROOT / "hf"
TORCH_CACHE = CACHE_ROOT / "torch"
HF_CACHE.mkdir(parents=True, exist_ok=True)
TORCH_CACHE.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TORCH_HOME"] = str(TORCH_CACHE)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torchvision.models as tv_models
from huggingface_hub import HfApi, snapshot_download

HF_MODELS = [
    "openai/clip-vit-base-patch16",
    "openai/clip-vit-large-patch14",
    "google/siglip-base-patch16-384",
    "microsoft/deberta-v3-base",
    "FacebookAI/roberta-base",
    "google/vit-base-patch16-224",
    "google-bert/bert-base-uncased",
    "Salesforce/blip-itm-base-coco",
    "Salesforce/blip-image-captioning-base",
]


def main() -> None:
    print(f"HF_HOME    = {HF_CACHE}", flush=True)
    print(f"TORCH_HOME = {TORCH_CACHE}", flush=True)
    print(f"HTTP_PROXY = {os.environ.get('HTTP_PROXY', '<none>')}", flush=True)

    api = HfApi()
    base_ignore = ["*.msgpack", "*.h5", "*.ot", "*.onnx", "flax_*", "tf_*", "rust_*", "*.tflite"]

    for repo_id in HF_MODELS:
        print(f"\n>>> Checking & downloading {repo_id} ...", flush=True)
        files = api.list_repo_files(repo_id=repo_id)
        ignore = list(base_ignore)
        has_safetensors = any(f.endswith(".safetensors") for f in files)
        if has_safetensors:
            ignore.append("*.bin")
        local_path = snapshot_download(repo_id=repo_id, ignore_patterns=ignore)
        print(f"    OK (safetensors={has_safetensors}) -> {local_path}", flush=True)

    print("\n>>> Downloading torchvision resnet50 weights ...", flush=True)
    _ = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
    print("    OK -> ResNet50 cached.", flush=True)
    print("\nALL PRETRAINED WEIGHTS CACHED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
