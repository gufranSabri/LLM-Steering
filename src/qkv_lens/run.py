# qkv_lens: per source (o and/or q), a detector-attribution LOCATE (src/qkv_lens/locate.py) + per-instance DIRECTION
# (src/qkv_lens/direction.py), steered in that source's own space with its own alpha.

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import numpy as np

from src.protocol.intervene import additive_intervention
from src.protocol.runner import Steering, run_method
from src.qkv_lens.detector_utils import ensure_detector_trained, load_detector
from src.qkv_lens.direction import make_router
from src.qkv_lens.fold_splits import holdout_tag, qkv_lens_index, write_holdout_split
from src.qkv_lens.locate import DATASET, select_heads


def run(cfg, run_name: str) -> dict:
    p, m = cfg.protocol, cfg.method
    tag = holdout_tag(p.seed, p.val_ratio, p.probe_data_fraction)

    def prepare(ctx):
        # Detector 1-i serves steering fold i; training it here keeps it off the GPU while the eval model is loaded.
        qkv_index = qkv_lens_index(ctx.df, DATASET)
        split = write_holdout_split(DATASET, qkv_index, p.num_fold, p.seed, p.val_ratio, p.probe_data_fraction,
                                    ctx.cache_root / "fold_splits")
        states = []
        for fold in ctx.folds:
            heads = {}
            for source in m.source_list():
                ensure_detector_trained(cfg.llm.alias, DATASET, source, 1 - fold.index, tag, split)
                heads[source] = select_heads(cfg.llm.alias, source, 1 - fold.index, tag, qkv_index[fold.val], m, p.seed,
                                             ctx.geom.num_layers, ctx.geom.num_heads, ctx.cache_root / "qkv_lens")
            states.append((heads, qkv_index))
        return states

    def build(ctx, fold, state, lm):
        heads, qkv_index = state
        question = list(ctx.df["Question"])
        questions = {int(qkv_index[i]): question[i] for i in np.concatenate([fold.train, fold.val])}
        routes = {
            source: make_router(cfg.llm.alias, load_detector(cfg.llm.alias, DATASET, source, 1 - fold.index, tag), questions,
                                lm, source_heads, m, p.seed, ctx.geom.num_heads, ctx.geom.head_dim)
            for source, source_heads in heads.items()
        }

        @contextmanager
        def steer(question, unsteered, generation):
            with ExitStack() as stack:
                for source, route in routes.items():
                    stack.enter_context(additive_intervention(lm.model, route(question, unsteered), m.alpha(source), generation, site=source))
                yield

        return Steering([(source, *lh) for source, source_heads in heads.items() for lh in source_heads], steer)

    return run_method(cfg, run_name, prepare, build)
