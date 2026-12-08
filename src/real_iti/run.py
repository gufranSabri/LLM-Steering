# REAL_ITI as released: OneForAll.py rankings -> validate_2fold.py --method REAL --use_center_of_mass.

from __future__ import annotations

from src.iti.direction import layer_directions
from src.protocol.runner import additive_steering, run_method
from src.real_common.locate import ensure_rankings, get_vq_top_heads


def run(cfg, run_name: str) -> dict:
    m = cfg.method

    def prepare(ctx):
        ctx.features()
        return [ensure_rankings(ctx, fold, m) for fold in ctx.folds]

    def build(ctx, fold, rankings, lm):
        top = get_vq_top_heads(rankings, m.num_heads)
        weighted = top if m.adaptive_strength else [(lh, 1.0) for lh, _ in top]
        directions = layer_directions(weighted, ctx.features(), fold.train, fold.val, ctx.geom.num_heads, ctx.geom.head_dim)
        return additive_steering(lm, directions, m.alpha, [lh for lh, _ in top])

    return run_method(cfg, run_name, prepare, build)
