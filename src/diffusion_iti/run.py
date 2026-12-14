# diffusion_iti: REAL's pipeline with a per-head denoiser pair in place of the VQ-AE + GRU scorer (locate.py); same push as real_iti.

from __future__ import annotations

from src.diffusion_iti.locate import rank_heads
from src.real_common.per_head import run_ranked


def run(cfg, run_name: str) -> dict:
    return run_ranked(cfg, run_name, rank_heads)
