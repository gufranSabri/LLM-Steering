# Detector f_theta: per-token backbone -> temporal encoder -> hallucination
# logit. Vendored from reference/papers/code/QKV-Lens/src/models/classifier.py.
# encode_tokens stays a plain differentiable path -- locate.py takes
# Integrated Gradients through it.

from __future__ import annotations

import torch
import torch.nn as nn

from src.qkv_lens.utils.flat_mlp import FlatMLP
from src.qkv_lens.utils.temporal import TemporalEncoder


class QKVHalluDetector(nn.Module):
    # Input:  (B, T, C, L, M) token feature fields + (B, T) padding mask
    # Output: (B,) logits -- raw, NOT sigmoided.

    def __init__(self, model_cfg, field_shape: tuple[int, int], in_ch: int):
        super().__init__()
        self.in_ch = in_ch
        n_rows, n_segments = field_shape
        self.backbone = FlatMLP(
            n_rows=n_rows, n_segments=n_segments,
            embed_dim=model_cfg.embed_dim, dropout=model_cfg.dropout, in_ch=in_ch,
            use_proj=model_cfg.use_proj,
        )
        self.temporal = TemporalEncoder(
            input_dim=self.backbone.embed_dim,
            conv_layers=model_cfg.conv1d_layers,
            lstm_hidden=model_cfg.lstm_hidden,
            lstm_layers=model_cfg.lstm_layers,
            dropout=model_cfg.dropout,
            use_lstm=model_cfg.use_lstm,
            use_attn_pool=model_cfg.use_attn_pool,
        )

        head_in = self.temporal.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(head_in, 1),
        )

    def encode_tokens(self, images: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        if c != self.in_ch:
            raise ValueError(f"expected {self.in_ch} channel(s), got {c}")
        flat = images.reshape(b * t, c, h, w)
        emb = self.backbone(flat)
        return emb.reshape(b, t, -1)

    def forward(self, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        combined = self.temporal(self.encode_tokens(images), mask)
        return self.head(combined).squeeze(-1)
