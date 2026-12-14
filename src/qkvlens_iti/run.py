# qkvlens_iti: QKV-Lens's detector-attribution LOCATE (locate.py), then the same push as iti and real_iti.

from __future__ import annotations

from src.qkvlens_iti.locate import rank_heads
from src.real_common.per_head import run_ranked


def run(cfg, run_name: str) -> dict:
    return run_ranked(cfg, run_name, rank_heads)
