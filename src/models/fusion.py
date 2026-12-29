"""Six controlled multimodal fusion architectures including Proposed CMAG-Net."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import BackboneOutput, masked_mean_pool


@dataclass
class ModelOutput:
    logits: torch.Tensor
    text_logits: Optional[torch.Tensor] = None
    image_logits: Optional[torch.Tensor] = None
    gate_weights: Optional[torch.Tensor] = None  # [B] scalar mean text weight in [0, 1]


class CrossModalAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Cross-Attention + FFN block (Query attends to Key/Value)."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        attn_out, _ = self.attn(
            q_n,
            kv_n,
            kv_n,
            key_padding_mask=kv_padding_mask,
            need_weights=False,
        )
        x = q + self.drop(attn_out)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class GatedMultimodalUnit(nn.Module):
    """Adaptive Gated Multimodal Unit (GMU) with interaction-aware gating."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj_t = nn.Linear(hidden_dim, hidden_dim)
        self.proj_v = nn.Linear(hidden_dim, hidden_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z_t: torch.Tensor, z_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_t = torch.tanh(self.proj_t(z_t))
        h_v = torch.tanh(self.proj_v(z_v))
        ctx = torch.cat([z_t, z_v, z_t * z_v, torch.abs(z_t - z_v)], dim=-1)
        gate = torch.sigmoid(self.gate_net(ctx))  # [B, D]
        fused = gate * h_t + (1.0 - gate) * h_v
        return fused, gate.mean(dim=-1)


def make_mlp(in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Dropout(dropout),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_classes),
    )


class MultimodalClassifier(nn.Module):
    """Unified wrapper pairing any Backbone with any Fusion Head & Modality Mode.

    Supported `fusion_type`:
      - `concat`: Feature concatenation + MLP (Early/Mid baseline)
      - `late`: Independent modality classifiers + learnable logit fusion
      - `bilinear`: Explicit [t; v; t*v; |t-v|] interaction MLP
      - `gmu`: Gated Multimodal Unit over global pooled features
      - `cross_attn`: Bidirectional Token-Patch Cross-Attention + concat MLP
      - `cmag`: Proposed CMAG-Net (Cross-Attention + Adaptive GMU + Modality Dropout + Aux Heads)

    Supported `modality_mode`:
      - `multimodal` (default)
      - `text_only` (strict unimodal ablation — trains & evaluates text branch only)
      - `image_only` (strict unimodal ablation — trains & evaluates vision branch only)
    """

    def __init__(
        self,
        backbone: nn.Module,
        fusion_type: str = "cmag",
        hidden_dim: int = 512,
        num_classes: int = 3,
        num_heads: int = 8,
        num_cross_layers: int = 1,
        dropout: float = 0.3,
        modality_mode: str = "multimodal",
        modality_dropout_p: float = 0.15,
        use_cross_attn: bool = True,
        use_gmu: bool = True,
        use_aux_heads: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.modality_mode = modality_mode
        self.modality_dropout_p = modality_dropout_p
        self.use_cross_attn = use_cross_attn
        self.use_gmu = use_gmu
        self.use_aux_heads = use_aux_heads

        text_dim = int(backbone.text_dim)
        vision_dim = int(backbone.vision_dim)

        # Shared projections into fusion latent space
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Unimodal / Auxiliary heads
        self.text_head = make_mlp(hidden_dim, hidden_dim // 2, num_classes, dropout)
        self.image_head = make_mlp(hidden_dim, hidden_dim // 2, num_classes, dropout)

        # Fusion-specific submodules
        if fusion_type == "late":
            self.late_alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5 initial balance
        elif fusion_type == "concat":
            self.classifier = make_mlp(hidden_dim * 2, hidden_dim, num_classes, dropout)
        elif fusion_type == "bilinear":
            self.classifier = make_mlp(hidden_dim * 4, hidden_dim, num_classes, dropout)
        elif fusion_type == "gmu":
            self.gmu = GatedMultimodalUnit(hidden_dim, dropout=dropout)
            self.classifier = make_mlp(hidden_dim, hidden_dim // 2, num_classes, dropout)
        elif fusion_type == "cross_attn":
            self.t2v_layers = nn.ModuleList(
                [CrossModalAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_cross_layers)]
            )
            self.v2t_layers = nn.ModuleList(
                [CrossModalAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_cross_layers)]
            )
            self.classifier = make_mlp(hidden_dim * 2, hidden_dim, num_classes, dropout)
        elif fusion_type == "cmag":
            if use_cross_attn:
                self.t2v_layers = nn.ModuleList(
                    [CrossModalAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_cross_layers)]
                )
                self.v2t_layers = nn.ModuleList(
                    [CrossModalAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_cross_layers)]
                )
                self.norm_ut = nn.LayerNorm(hidden_dim)
                self.norm_uv = nn.LayerNorm(hidden_dim)
            if use_gmu:
                self.gmu = GatedMultimodalUnit(hidden_dim, dropout=dropout)
                self.classifier = make_mlp(hidden_dim * 3, hidden_dim, num_classes, dropout)
            else:
                self.classifier = make_mlp(hidden_dim * 4, hidden_dim, num_classes, dropout)
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

    def _apply_modality_dropout(
        self, u_t: torch.Tensor, u_v: torch.Tensor, mask_modality: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask_modality == "mask_image":
            return u_t, torch.zeros_like(u_v)
        if mask_modality == "mask_text":
            return torch.zeros_like(u_t), u_v

        if self.training and self.modality_dropout_p > 0.0:
            bsz = u_t.size(0)
            rand = torch.rand(bsz, device=u_t.device)
            # Half drop text, half drop image, never both on the same sample
            drop_t = (rand < (self.modality_dropout_p * 0.5)).unsqueeze(-1)
            drop_v = ((rand >= (self.modality_dropout_p * 0.5)) & (rand < self.modality_dropout_p)).unsqueeze(-1)
            u_t = u_t.masked_fill(drop_t, 0.0)
            u_v = u_v.masked_fill(drop_v, 0.0)
        return u_t, u_v

    def get_param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        """Separate backbone parameters (low LR) from fusion head parameters (high LR)."""
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm")
        bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_bb = name.startswith("backbone.")
            is_nd = any(nd in name for nd in no_decay)
            if is_bb and not is_nd:
                bb_decay.append(param)
            elif is_bb and is_nd:
                bb_no_decay.append(param)
            elif not is_bb and not is_nd:
                hd_decay.append(param)
            else:
                hd_no_decay.append(param)

        groups = []
        if bb_decay:
            groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay})
        if bb_no_decay:
            groups.append({"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
        if hd_decay:
            groups.append({"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay})
        if hd_no_decay:
            groups.append({"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0})
        return groups

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        mask_modality: str = "none",
    ) -> ModelOutput:
        feats: BackboneOutput = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            token_type_ids=token_type_ids,
        )

        z_t = self.text_proj(feats.text_pooled)
        z_v = self.vision_proj(feats.vision_pooled)

        # Unimodal training/eval modes (Perspective A ablation)
        if self.modality_mode == "text_only":
            logits = self.text_head(z_t)
            return ModelOutput(logits=logits, text_logits=logits)
        if self.modality_mode == "image_only":
            logits = self.image_head(z_v)
            return ModelOutput(logits=logits, image_logits=logits)

        # Optional inference-time modality masking (Perspective B ablation)
        if mask_modality == "mask_image":
            z_v = torch.zeros_like(z_v)
        elif mask_modality == "mask_text":
            z_t = torch.zeros_like(z_t)

        text_logits = self.text_head(z_t) if (self.fusion_type == "late" or self.use_aux_heads) else None
        image_logits = self.image_head(z_v) if (self.fusion_type == "late" or self.use_aux_heads) else None

        if self.fusion_type == "late":
            if mask_modality == "mask_image":
                return ModelOutput(logits=text_logits, text_logits=text_logits, image_logits=image_logits)
            if mask_modality == "mask_text":
                return ModelOutput(logits=image_logits, text_logits=text_logits, image_logits=image_logits)
            alpha = torch.sigmoid(self.late_alpha)
            logits = alpha * text_logits + (1.0 - alpha) * image_logits
            gate_w = alpha.expand(z_t.size(0))
            return ModelOutput(logits=logits, text_logits=text_logits, image_logits=image_logits, gate_weights=gate_w)

        if self.fusion_type == "concat":
            logits = self.classifier(torch.cat([z_t, z_v], dim=-1))
            return ModelOutput(logits=logits, text_logits=text_logits, image_logits=image_logits)

        if self.fusion_type == "bilinear":
            inter = torch.cat([z_t, z_v, z_t * z_v, torch.abs(z_t - z_v)], dim=-1)
            logits = self.classifier(inter)
            return ModelOutput(logits=logits, text_logits=text_logits, image_logits=image_logits)

        if self.fusion_type == "gmu":
            fused, gate_w = self.gmu(z_t, z_v)
            logits = self.classifier(fused)
            return ModelOutput(logits=logits, text_logits=text_logits, image_logits=image_logits, gate_weights=gate_w)

        # Sequence-level projection for cross_attn & cmag
        t_seq = self.text_proj(feats.text_seq)
        v_seq = self.vision_proj(feats.vision_seq)
        if mask_modality == "mask_image":
            v_seq = torch.zeros_like(v_seq)
        elif mask_modality == "mask_text":
            t_seq = torch.zeros_like(t_seq)

        # key_padding_mask: True means IGNORE this position in PyTorch MultiheadAttention
        txt_pad_mask = (feats.text_mask == 0)
        # Guard against all-True row which produces NaN in softmax
        all_pad = txt_pad_mask.all(dim=1)
        if all_pad.any():
            txt_pad_mask = txt_pad_mask.clone()
            txt_pad_mask[all_pad, 0] = False

        if self.fusion_type == "cross_attn":
            h_t, h_v = t_seq, v_seq
            for t2v, v2t in zip(self.t2v_layers, self.v2t_layers):
                h_t_new = t2v(h_t, h_v)
                h_v_new = v2t(h_v, h_t, kv_padding_mask=txt_pad_mask)
                h_t, h_v = h_t_new, h_v_new
            z_tv = masked_mean_pool(h_t, feats.text_mask)
            z_vt = h_v.mean(dim=1)
            logits = self.classifier(torch.cat([z_tv, z_vt], dim=-1))
            return ModelOutput(logits=logits, text_logits=text_logits, image_logits=image_logits)

        # Proposed CMAG-Net
        if self.use_cross_attn:
            h_t, h_v = t_seq, v_seq
            for t2v, v2t in zip(self.t2v_layers, self.v2t_layers):
                h_t_new = t2v(h_t, h_v)
                h_v_new = v2t(h_v, h_t, kv_padding_mask=txt_pad_mask)
                h_t, h_v = h_t_new, h_v_new
            z_tv = masked_mean_pool(h_t, feats.text_mask)
            z_vt = h_v.mean(dim=1)
            u_t = self.norm_ut(z_t + z_tv)
            u_v = self.norm_uv(z_v + z_vt)
        else:
            u_t, u_v = z_t, z_v

        u_t, u_v = self._apply_modality_dropout(u_t, u_v, mask_modality=mask_modality)

        gate_w = None
        if self.use_gmu:
            h_gmu, gate_w = self.gmu(u_t, u_v)
            fused_vec = torch.cat([h_gmu, u_t * u_v, torch.abs(u_t - u_v)], dim=-1)
        else:
            fused_vec = torch.cat([u_t, u_v, u_t * u_v, torch.abs(u_t - u_v)], dim=-1)

        logits = self.classifier(fused_vec)
        return ModelOutput(
            logits=logits,
            text_logits=text_logits,
            image_logits=image_logits,
            gate_weights=gate_w,
        )
