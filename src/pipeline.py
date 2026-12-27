# One experiment: locate the heads, compute their pushes, then steer with them under the shared protocol.

from __future__ import annotations

from src.common import require
from src.config import DIRECTION, LOCATE, STEER, Config
from src.protocol.runner import Steering, run_method
from src.tune import tune


def check_value_heads(m, geom) -> None:
    # On models with fewer value heads than heads, disco numbers the value heads and every other method the heads they serve.
    if geom.num_value_heads == geom.num_heads:
        return
    if "disco" in (m.locate.method, m.direction.method):
        ok = m.locate.method == m.direction.method and m.steer.method not in ("mixture", "student")
    else:
        ok = m.direction.method != "push_decomp" or m.steer.method in ("mixture", "student")
    require(ok, f"{m.locate.method} + {m.direction.method} + {m.steer.method} does not work on a model with shared value heads")


def prepare(ctx) -> list:
    m = ctx.cfg.method
    check_value_heads(m, ctx.geom)
    ranked = LOCATE[m.locate.method].locate(ctx, m.locate)
    direction = DIRECTION[m.direction.method]
    if m.tune:
        return tune(ctx, ranked, direction.compute(ctx, ranked, m.direction), STEER[m.steer.method].steer)
    picked = [{site: heads[: m.locate.num_heads] for site, heads in ranking.items()} for ranking in ranked]
    return direction.compute(ctx, picked, m.direction)


def build(ctx, fold, direction, lm) -> Steering:
    m = ctx.cfg.method
    method = STEER[m.steer.method]
    if m.steer.method == "student":
        # It is trained here, because it learns from the steered eval model.
        steer, info = method.steer(ctx, fold, lm, direction.parts, m.steer)
    else:
        steer, info = method.steer(lm, direction.parts, m.steer)
    return Steering(direction.heads, steer, direction.info | info)


def run(cfg: Config, run_name: str) -> dict:
    return run_method(cfg, run_name, prepare, build)
