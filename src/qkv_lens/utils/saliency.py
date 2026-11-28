# Turns a detector's per-token (T, L, M) saliency into a fixed set of Sites
# to steer, for ONE instance. Two independent choices:
#
# - collapse: how the generated-token axis T becomes one (L, M) map
#   ("first"/"last"/"average" generated token).
# - site_mode: where picked locations become steering Sites --
#   "o_proj" maps every pick back to Q's head-slice of o_proj.input (the
#   exact ITI site, so the two methods' Sites are directly comparable);
#   "qkv" maps picks to q_proj.output directly, the same point the
#   saliency was actually measured at.
#
# The detector's field has M=n_heads segments for Q (confirmed from the
# trained checkpoint: field_shape=(32,32) on a 32-head model) -- so Q's
# segment index IS the Q-head index. Both modes are Q-only for now: K's own
# M segments don't align with its real (narrower, GQA) head boundaries,
# since the detector pooled K down to the same M as Q to stack channels,
# and there's no real IG attribution at K's native resolution without
# retraining the detector there -- rather than mix a magnitude heuristic
# for K into a top-K ranking built from real attribution for Q, K is left
# out of site selection entirely until that's done properly.

from __future__ import annotations

import torch

from src._vendor.qkv_hooks import ModelGeometry
from src.wrapper import Site

COLLAPSE_MODES = ("first", "last", "average")
SITE_MODES = ("o_proj", "qkv")


def collapse_tokens(saliency: torch.Tensor, mode: str) -> torch.Tensor:
    # saliency: (T, L, M) -> (L, M)
    if mode not in COLLAPSE_MODES:
        raise ValueError(f"collapse mode must be one of {COLLAPSE_MODES}, got {mode!r}")
    if saliency.shape[0] == 0:
        raise ValueError("saliency has zero generated tokens; cannot collapse")
    if mode == "first":
        return saliency[0]
    if mode == "last":
        return saliency[-1]
    return saliency.mean(dim=0)


def _top_q_heads(saliency_lm: torch.Tensor, top_k: int, geom: ModelGeometry) -> list[tuple[int, int]]:
    # saliency_lm: (L, M), M == geom.n_heads (Q is head-aligned by construction).
    L, M = saliency_lm.shape
    if M != geom.n_heads:
        raise ValueError(
            f"saliency's M={M} does not match this model's n_heads={geom.n_heads}; "
            "both site modes assume the detector's segments are Q-head-aligned."
        )
    flat = saliency_lm.reshape(-1)
    top_idx = torch.topk(flat, k=min(top_k, flat.numel())).indices.tolist()
    return [divmod(idx, M) for idx in top_idx]  # [(layer, head), ...]


def pick_o_proj_sites(saliency_lm: torch.Tensor, top_k: int, geom: ModelGeometry) -> list[Site]:
    return [
        Site(layer=layer, module="o_proj", hook_point="input",
             start=head * geom.head_dim, stop=(head + 1) * geom.head_dim)
        for layer, head in _top_q_heads(saliency_lm, top_k, geom)
    ]


def pick_qkv_sites(saliency_lm: torch.Tensor, top_k: int, geom: ModelGeometry) -> list[Site]:
    # Q-only: picks the same (layer, head) locations as pick_o_proj_sites,
    # but targets q_proj's own output -- the point the saliency was measured
    # at -- instead of o_proj.input.
    return [
        Site(layer=layer, module="q_proj", hook_point="output",
             start=head * geom.head_dim, stop=(head + 1) * geom.head_dim)
        for layer, head in _top_q_heads(saliency_lm, top_k, geom)
    ]
