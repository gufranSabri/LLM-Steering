# REAL as released: OneForAll.py rankings, then validate_2fold.py --method REAL --use_center_of_mass (steer=iti) or REAL_LoFiT (steer=lofit).

from __future__ import annotations

from src.protocol.runner import run_method
from src.real_common.locate import ensure_rankings
from src.real_common.steering import build_steering


def run(cfg, run_name: str) -> dict:
    m = cfg.method

    def prepare(ctx):
        if m.steer == "iti":
            ctx.features()
        return [ensure_rankings(ctx, fold, m) for fold in ctx.folds]

    def build(ctx, fold, rankings, lm):
        return build_steering(ctx, fold, rankings, lm, m)

    return run_method(cfg, run_name, prepare, build)
