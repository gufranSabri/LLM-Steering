# Loads the trained QKV hallucination detector (detectors/<alias>_truthfulqa/
# best.pt) and builds the (T, L, M, C) field its backbone expects, from raw
# Q/K activations -- same construction honest_llama... no, QKV-Lens's own
# src/extract/tensor_ops.py used (mean_pool_segments each channel down to
# the checkpoint's own M, stack channels in PROJECTIONS order).

from __future__ import annotations

import types
from pathlib import Path

import torch

from src.qkv_lens.utils.classifier import QKVHalluDetector

PROJECTIONS = ("Q", "K", "V")


def _namespace(d: dict):
    return types.SimpleNamespace(**{k: (_namespace(v) if isinstance(v, dict) else v) for k, v in d.items()})


def pool_segments(raw: torch.Tensor, n_segments: int) -> torch.Tensor:
    # raw: (..., D) -> (..., n_segments), mean-pooled over equal-width chunks.
    d = raw.shape[-1]
    if d % n_segments != 0:
        raise ValueError(f"feature dim D={d} is not divisible by n_segments={n_segments}")
    segment_size = d // n_segments
    chunked = raw.reshape(*raw.shape[:-1], n_segments, segment_size)
    return chunked.mean(dim=-1)


class Detector:
    def __init__(self, model: QKVHalluDetector, keep_channels: list[str], stats: dict, field_shape: tuple[int, int]):
        self.model = model
        self.keep_channels = keep_channels  # e.g. ["Q", "K"], PROJECTIONS order
        self.stats = stats                  # {"Q": {"mean", "std"}, ...}
        self.n_rows, self.n_segments = field_shape  # (L, M)

    def normalize(self, pooled: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # pooled: {"Q": (T, L, M), ...} -> same shape, standardised per channel.
        out = {}
        for name in self.keep_channels:
            s = self.stats[name]
            out[name] = (pooled[name] - s["mean"]) / s["std"]
        return out

    def build_field(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        # raw: {"Q": (T, L, D_q), "K": (T, L, D_kv), ...} (D may differ per
        # channel; each is independently pooled to this detector's own M).
        # Returns (T, C, L, M), C in self.keep_channels order -- the shape
        # QKVHalluDetector.encode_tokens expects per token.
        pooled = {name: pool_segments(raw[name].float(), self.n_segments) for name in self.keep_channels}
        pooled = self.normalize(pooled)
        return torch.stack([pooled[name] for name in self.keep_channels], dim=1)  # (T, C, L, M)


def load_detector(checkpoint_path: str | Path, device=None) -> Detector:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"detector checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device or "cpu", weights_only=False)

    cfg = _namespace(ckpt["config"])
    field_shape = tuple(ckpt["field_shape"])
    in_ch = ckpt["in_ch"]

    model = QKVHalluDetector(cfg.model, field_shape=field_shape, in_ch=in_ch)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if device is not None:
        model.to(device)

    # Always PROJECTIONS-order ("Q","K","V" filtered), matching how the
    # original dataset built channel_names at training time -- never trust
    # keep_channels' own stored order.
    keep_channels = [p for p in PROJECTIONS if p in cfg.model.keep_channels]
    return Detector(model=model, keep_channels=keep_channels, stats=ckpt["stats"], field_shape=field_shape)
