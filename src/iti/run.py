# ITI as REAL_ICLR's baseline: validate_2fold.py --method iti --use_center_of_mass (probe-ranked heads, strength 1.0).

from __future__ import annotations

from src.iti.direction import layer_directions
from src.iti.locate import get_top_heads
from src.protocol.runner import additive_steering, run_method


def run(cfg, run_name: str) -> dict:
    p, m = cfg.protocol, cfg.method

    def prepare(ctx):
        f = ctx.features()
        return [
            get_top_heads(p.seed, fold.train, fold.val, f.separated_acts, f.separated_labels, ctx.geom.num_layers,
                          ctx.geom.num_heads, m.num_heads, p.probe_data_fraction)
            for fold in ctx.folds
        ]

    def build(ctx, fold, top_heads, lm):
        directions = layer_directions([(lh, 1.0) for lh in top_heads], ctx.features(), fold.train, fold.val,
                                      ctx.geom.num_heads, ctx.geom.head_dim)
        return additive_steering(lm, directions, m.alpha, top_heads)

    return run_method(cfg, run_name, prepare, build)
