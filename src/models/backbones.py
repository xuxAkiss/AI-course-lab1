"""Unified multimodal backbone wrappers (CLIP, SigLIP, BLIP, Dual-Encoder, Dummy)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    BlipForImageTextRetrieval,
    CLIPModel,
    CLIPVisionModel,
    SiglipModel,
)

from src.data.dataset import extract_image_norm_params


@dataclass
class BackboneOutput:
    """Standardized sequence + pooled representations from any vision-language backbone."""

    text_seq: torch.Tensor       # [B, L_t, D_t]
    text_mask: torch.Tensor      # [B, L_t] (1=valid, 0=pad)
    text_pooled: torch.Tensor    # [B, D_t]
    vision_seq: torch.Tensor     # [B, L_v, D_v]
    vision_pooled: torch.Tensor  # [B, D_v]


def masked_mean_pool(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings over valid (non-pad) positions."""
    m = mask.unsqueeze(-1).to(seq.dtype)
    denom = m.sum(dim=1).clamp(min=1e-6)
    return (seq * m).sum(dim=1) / denom


class DummyTokenizer:
    """Zero-dependency tokenizer for fast battery-safe CPU unit tests."""

    def __init__(self, vocab_size: int = 1024) -> None:
        self.vocab_size = vocab_size

    def __call__(
        self,
        texts,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 32,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        encoded = []
        for t in texts:
            toks = [1 + (abs(hash(w)) % (self.vocab_size - 2)) for w in t.split()[:max_length]]
            if not toks:
                toks = [1]
            encoded.append(toks)
        max_l = max(len(x) for x in encoded)
        ids = torch.zeros((len(encoded), max_l), dtype=torch.long)
        mask = torch.zeros((len(encoded), max_l), dtype=torch.long)
        for i, toks in enumerate(encoded):
            ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            mask[i, : len(toks)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class DummyBackbone(nn.Module):
    """Tiny synthetic backbone for instant CPU smoke tests without GPU or downloads."""

    def __init__(self, hidden_dim: int = 64, vocab_size: int = 1024) -> None:
        super().__init__()
        self.text_dim = hidden_dim
        self.vision_dim = hidden_dim
        self.emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.txt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, hidden_dim // 2, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=4, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        pass

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        text_seq = self.txt_proj(self.emb(input_ids))
        text_pooled = masked_mean_pool(text_seq, attention_mask)
        feat_map = self.cnn(pixel_values)  # [B, D, 4, 4]
        vision_seq = feat_map.flatten(2).transpose(1, 2)  # [B, 16, D]
        vision_pooled = vision_seq.mean(dim=1)
        return BackboneOutput(
            text_seq=text_seq,
            text_mask=attention_mask,
            text_pooled=text_pooled,
            vision_seq=vision_seq,
            vision_pooled=vision_pooled,
        )


class CLIPBackbone(nn.Module):
    """Wraps HuggingFace CLIPModel, projecting both sequences into CLIP's aligned space."""

    def __init__(self, model_name: str, use_projected_seq: bool = True) -> None:
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name, dtype=torch.float32, use_kernels=False)
        self.use_projected_seq = use_projected_seq
        proj_dim = int(self.clip.config.projection_dim)
        if use_projected_seq:
            self.text_dim = proj_dim
            self.vision_dim = proj_dim
        else:
            self.text_dim = int(self.clip.config.text_config.hidden_size)
            self.vision_dim = int(self.clip.config.vision_config.hidden_size)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self.clip.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        text_out = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        vision_out = self.clip.vision_model(pixel_values=pixel_values)

        if self.use_projected_seq:
            text_seq = self.clip.text_projection(text_out.last_hidden_state)
            text_pooled = self.clip.text_projection(text_out.pooler_output)
            vision_seq = self.clip.visual_projection(vision_out.last_hidden_state)
            vision_pooled = self.clip.visual_projection(vision_out.pooler_output)
        else:
            text_seq = text_out.last_hidden_state
            text_pooled = text_out.pooler_output
            vision_seq = vision_out.last_hidden_state
            vision_pooled = vision_out.pooler_output

        return BackboneOutput(
            text_seq=text_seq,
            text_mask=attention_mask,
            text_pooled=text_pooled,
            vision_seq=vision_seq,
            vision_pooled=vision_pooled,
        )


class SigLIPBackbone(nn.Module):
    """Wraps HuggingFace SiglipModel (native aligned vision-language representations)."""

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.siglip = SiglipModel.from_pretrained(model_name, dtype=torch.float32, use_kernels=False)
        self.text_dim = int(self.siglip.config.text_config.hidden_size)
        self.vision_dim = int(self.siglip.config.vision_config.hidden_size)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self.siglip.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        text_out = self.siglip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        vision_out = self.siglip.vision_model(pixel_values=pixel_values)

        text_seq = text_out.last_hidden_state
        text_pooled = text_out.pooler_output
        vision_seq = vision_out.last_hidden_state
        vision_pooled = vision_out.pooler_output

        return BackboneOutput(
            text_seq=text_seq,
            text_mask=attention_mask,
            text_pooled=text_pooled,
            vision_seq=vision_seq,
            vision_pooled=vision_pooled,
        )


class BLIPBackbone(nn.Module):
    """Wraps HuggingFace BlipForImageTextRetrieval into the unified sequence+pooled interface."""

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.blip = BlipForImageTextRetrieval.from_pretrained(model_name, dtype=torch.float32, use_kernels=False)
        proj_dim = int(self.blip.config.image_text_hidden_size)
        self.text_dim = proj_dim
        self.vision_dim = proj_dim

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled and hasattr(self.blip, "vision_model") and hasattr(self.blip.vision_model, "gradient_checkpointing_enable"):
            # Only checkpoint vision_model to avoid upstream BlipTextEmbeddings in-place `+=` error
            self.blip.vision_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        vision_out = self.blip.vision_model(pixel_values=pixel_values)
        text_out = self.blip.text_encoder(input_ids=input_ids, attention_mask=attention_mask)

        text_seq = self.blip.text_proj(text_out.last_hidden_state)
        text_pooled = self.blip.text_proj(text_out.last_hidden_state[:, 0, :])
        vision_seq = self.blip.vision_proj(vision_out.last_hidden_state)
        vision_pooled = self.blip.vision_proj(vision_out.last_hidden_state[:, 0, :])

        return BackboneOutput(
            text_seq=text_seq,
            text_mask=attention_mask,
            text_pooled=text_pooled,
            vision_seq=vision_seq,
            vision_pooled=vision_pooled,
        )


class TorchvisionResNetEncoder(nn.Module):
    """Extracts both spatial patch sequence [B, H*W, C] and global pooled [B, C] from ResNet."""

    def __init__(self, arch: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        if arch == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet50(weights=weights)
            self.out_dim = 2048
        elif arch == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet18(weights=weights)
            self.out_dim = 512
        else:
            raise ValueError(f"Unsupported torchvision arch: {arch}")
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
        )

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(pixel_values)  # [B, C, H, W]
        seq = feat.flatten(2).transpose(1, 2)  # [B, H*W, C]
        pooled = seq.mean(dim=1)
        return seq, pooled


class DualEncoderBackbone(nn.Module):
    """Combines an independent HF Text Encoder with an independent Vision Encoder."""

    def __init__(
        self,
        text_model_name: str,
        vision_model_name: str,
        vision_type: str = "hf_auto",
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name, dtype=torch.float32, use_kernels=False)
        self.text_dim = int(self.text_encoder.config.hidden_size)
        self.vision_type = vision_type

        if vision_type == "torchvision":
            self.vision_encoder = TorchvisionResNetEncoder(arch=vision_model_name, pretrained=True)
            self.vision_dim = self.vision_encoder.out_dim
        elif vision_type == "clip_vision":
            self.vision_encoder = CLIPVisionModel.from_pretrained(vision_model_name, dtype=torch.float32, use_kernels=False)
            self.vision_dim = int(self.vision_encoder.config.hidden_size)
        else:
            self.vision_encoder = AutoModel.from_pretrained(vision_model_name, dtype=torch.float32, use_kernels=False)
            self.vision_dim = int(self.vision_encoder.config.hidden_size)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if not enabled:
            return
        if hasattr(self.text_encoder, "gradient_checkpointing_enable"):
            self.text_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(self.vision_encoder, "gradient_checkpointing_enable"):
            self.vision_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        text_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "deberta" not in self.text_encoder.__class__.__name__.lower():
            text_kwargs["token_type_ids"] = token_type_ids
        text_out = self.text_encoder(**text_kwargs)
        text_seq = text_out.last_hidden_state
        text_pooled = masked_mean_pool(text_seq, attention_mask)

        if self.vision_type == "torchvision":
            vision_seq, vision_pooled = self.vision_encoder(pixel_values)
        else:
            vis_out = self.vision_encoder(pixel_values=pixel_values)
            vision_seq = vis_out.last_hidden_state
            if hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None:
                vision_pooled = vis_out.pooler_output
            else:
                vision_pooled = vision_seq.mean(dim=1)

        return BackboneOutput(
            text_seq=text_seq,
            text_mask=attention_mask,
            text_pooled=text_pooled,
            vision_seq=vision_seq,
            vision_pooled=vision_pooled,
        )


def apply_partial_freezing(
    backbone: nn.Module,
    unfreeze_last_n_text: Optional[int] = None,
    unfreeze_last_n_vision: Optional[int] = None,
) -> Dict[str, int]:
    """Freeze lower transformer layers on large backbones to fit 8GB VRAM without WDDM paging.

    Always keeps top-K layers, final LayerNorms, poolers, and vision-language projections trainable.
    """
    if unfreeze_last_n_text is None and unfreeze_last_n_vision is None:
        total = sum(p.numel() for p in backbone.parameters())
        return {"total": total, "trainable": total}

    import re

    layer_re = re.compile(r"\.layers\.(\d+)\.|\.layer\.(\d+)\.")

    # Discover max layer index separately for text and vision submodules
    max_text_layer = -1
    max_vis_layer = -1
    for name, _ in backbone.named_parameters():
        m = layer_re.search(name)
        if not m:
            continue
        idx = int(m.group(1) if m.group(1) is not None else m.group(2))
        is_vis = any(k in name for k in ("vision", "visual"))
        if is_vis:
            max_vis_layer = max(max_vis_layer, idx)
        else:
            max_text_layer = max(max_text_layer, idx)

    text_cutoff = (max_text_layer - unfreeze_last_n_text + 1) if (unfreeze_last_n_text is not None and max_text_layer >= 0) else -1
    vis_cutoff = (max_vis_layer - unfreeze_last_n_vision + 1) if (unfreeze_last_n_vision is not None and max_vis_layer >= 0) else -1

    always_keep = ("projection", "proj", "post_layernorm", "final_layer_norm", "pooler", "head", "layernorm")

    for name, param in backbone.named_parameters():
        is_vis = any(k in name for k in ("vision", "visual"))
        cutoff = vis_cutoff if is_vis else text_cutoff
        limit_set = (unfreeze_last_n_vision is not None) if is_vis else (unfreeze_last_n_text is not None)
        if not limit_set:
            param.requires_grad = True
            continue

        m = layer_re.search(name)
        if m:
            idx = int(m.group(1) if m.group(1) is not None else m.group(2))
            param.requires_grad = idx >= cutoff
        elif any(k in name.lower() for k in always_keep) and "embeddings" not in name.lower():
            param.requires_grad = True
        else:
            # Freeze bottom embeddings / patch convs when partial freezing is active
            param.requires_grad = False

    total = sum(p.numel() for p in backbone.parameters())
    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


class SiglipTokenizerWrapper:
    """Module-level picklable wrapper ensuring SigLIP always returns attention_mask on Windows spawn."""

    def __init__(self, base_tokenizer: Any) -> None:
        self.base_tok = base_tokenizer

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        out = self.base_tok(
            texts,
            padding="max_length",
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
        )
        if "attention_mask" not in out:
            pad_id = self.base_tok.pad_token_id if self.base_tok.pad_token_id is not None else 1
            mask = (out["input_ids"] != pad_id).long()
            mask[:, 0] = 1
            out["attention_mask"] = mask
        return out


def build_backbone_and_processors(model_cfg: Dict[str, Any]) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Instantiate backbone, tokenizer, and image normalization metadata from config."""
    btype = model_cfg["backbone_type"]

    if btype == "dummy":
        backbone = DummyBackbone(hidden_dim=int(model_cfg.get("dummy_dim", 64)))
        tokenizer = DummyTokenizer()
        img_meta = {
            "image_size": int(model_cfg.get("image_size", 64)),
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "do_center_crop": True,
            "default_max_length": 32,
        }
        return backbone, tokenizer, img_meta

    if btype == "clip":
        name = model_cfg["model_name"]
        processor = AutoProcessor.from_pretrained(name)
        backbone = CLIPBackbone(name, use_projected_seq=model_cfg.get("use_projected_seq", True))
        img_size, mean, std, do_cc = extract_image_norm_params(processor.image_processor)
        max_len = min(int(model_cfg.get("max_length", 77)), int(backbone.clip.config.text_config.max_position_embeddings))
        return backbone, processor.tokenizer, {
            "image_size": img_size,
            "mean": mean,
            "std": std,
            "do_center_crop": do_cc,
            "default_max_length": max_len,
        }

    if btype == "siglip":
        name = model_cfg["model_name"]
        processor = AutoProcessor.from_pretrained(name)
        backbone = SigLIPBackbone(name)
        img_size, mean, std, do_cc = extract_image_norm_params(processor.image_processor)
        max_len = min(int(model_cfg.get("max_length", 64)), int(backbone.siglip.config.text_config.max_position_embeddings))
        return backbone, SiglipTokenizerWrapper(processor.tokenizer), {
            "image_size": img_size,
            "mean": mean,
            "std": std,
            "do_center_crop": do_cc,
            "default_max_length": max_len,
        }

    if btype == "blip":
        name = model_cfg["model_name"]
        processor = AutoProcessor.from_pretrained(name)
        backbone = BLIPBackbone(name)
        img_size, mean, std, do_cc = extract_image_norm_params(processor.image_processor)
        max_len = int(model_cfg.get("max_length", 96))
        return backbone, processor.tokenizer, {
            "image_size": img_size,
            "mean": mean,
            "std": std,
            "do_center_crop": do_cc,
            "default_max_length": max_len,
        }

    if btype == "dual":
        text_name = model_cfg["text_model_name"]
        vision_name = model_cfg["vision_model_name"]
        vision_type = model_cfg.get("vision_type", "hf_auto")
        tokenizer = AutoTokenizer.from_pretrained(text_name)
        backbone = DualEncoderBackbone(text_name, vision_name, vision_type=vision_type)
        if vision_type == "torchvision":
            img_size, mean, std, do_cc = (
                int(model_cfg.get("image_size", 224)),
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
                True,
            )
        else:
            img_proc = AutoImageProcessor.from_pretrained(vision_name)
            img_size, mean, std, do_cc = extract_image_norm_params(img_proc)
        max_len = int(model_cfg.get("max_length", 128))
        return backbone, tokenizer, {
            "image_size": img_size,
            "mean": mean,
            "std": std,
            "do_center_crop": do_cc,
            "default_max_length": max_len,
        }

    raise ValueError(f"Unknown backbone_type: {btype}")
