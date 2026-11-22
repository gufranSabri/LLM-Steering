# Generic pooling math over the last axis of a tensor, free of any
# model/HuggingFace dependency.

from __future__ import annotations

import torch

# Load-bearing order: a Q/K/V-shaped tensor's channel axis is addressed by
# projection name on both the read and (future) steering-write paths.
PROJECTIONS = ("Q", "K", "V")

POOL_MODES = ("mean", "max", "min", "strided")


def mean_pool_segments(raw: torch.Tensor, n_segments: int) -> torch.Tensor:
    return pool_segments(raw, n_segments, mode="mean")


def pool_segments(raw: torch.Tensor, n_segments: int, mode: str = "mean") -> torch.Tensor:
    # raw: (..., D) -> (..., n_segments). D must be divisible by n_segments --
    # a ragged final segment would cover a different span than the others.
    # mean/max pool each contiguous S-wide chunk; strided takes raw[..., ::S].
    if mode not in POOL_MODES:
        raise ValueError(f"pool mode must be one of {POOL_MODES}, got {mode!r}")

    d = raw.shape[-1]
    if n_segments <= 0:
        raise ValueError(f"n_segments must be positive, got {n_segments}")
    if d % n_segments != 0:
        raise ValueError(
            f"feature dim D={d} is not divisible by n_segments={n_segments}; "
            "pooling would drop or duplicate dimensions"
        )

    segment_size = d // n_segments

    if mode == "strided":
        return raw[..., ::segment_size][..., :n_segments]

    chunked = raw.reshape(*raw.shape[:-1], n_segments, segment_size)
    if mode == "max":
        return chunked.amax(dim=-1)
    if mode == "min":
        return chunked.amin(dim=-1)
    return chunked.mean(dim=-1)
