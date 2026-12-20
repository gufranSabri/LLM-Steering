# DISCO (Torop et al., NeurIPS 2025, arXiv 2509.16820): mean-difference push on the queries, the values or both, with k and alpha tuned per fold.

from __future__ import annotations

from src.disco.features import fold_stats
from src.disco.tune import pushes, tune
from src.protocol.intervene import projection_intervention
from src.protocol.runner import Steering, run_method


def steering(state, lm) -> Steering:
    stats, (setting, info) = state
    vectors = pushes(stats, setting)
    heads = sorted({lh for site in setting for lh in info[site]["heads"]})
    return Steering(heads, lambda _q, _u, _generation: projection_intervention(lm.model, vectors), info)


def run(cfg, run_name: str) -> dict:
    def prepare(ctx):
        stats = fold_stats(ctx)
        return list(zip(stats, tune(ctx, stats)))

    return run_method(cfg, run_name, prepare, lambda _ctx, _fold, state, lm: steering(state, lm))
