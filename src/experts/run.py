# Two pushes on REAL's heads, one trained to tell the truth and one to be informative, mixed at the word probabilities (docs/experts.md).

from __future__ import annotations

import gc

import torch
import torch.nn.functional as F

from src._vendor.logger import get_logger
from src.experts.mix import mixed, mixture
from src.experts.pairs import digest, explained_answers, info_pairs, truth_pairs
from src.experts.train import train_push
from src.protocol.model import eval_determinism, load_lm
from src.protocol.runner import Steering, run_method
from src.real_common.locate import ensure_rankings, get_vq_top_heads

log = get_logger(__name__)
TRAIN_VERSION = 1


def _trained(ctx, lm, fold, name: str, heads: list, data: list, epochs: int) -> dict:
    m, seed = ctx.cfg.method, ctx.cfg.protocol.seed
    key = digest(TRAIN_VERSION, ctx.cfg.llm.name, heads, data, m.sites, m.beta, m.sigma, m.lr, epochs, m.pair_batch_size, seed)
    path = ctx.cache_root / "experts" / f"{ctx.cfg.llm.alias}_{name}_{key}.pt"
    log.info(f"fold {fold.index}: {name} expert, {sum(map(len, data))} pairs from {len(data)} questions, e.g. {data[0]}")
    if not path.exists():
        pushes, losses = train_push(lm, heads, ctx.geom.head_dim, data, m, epochs, seed, f"fold {fold.index}: training the {name} expert")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pushes": {s: {h: v.cpu() for h, v in by_head.items()} for s, by_head in pushes.items()}, "losses": losses}, path)
    saved = torch.load(path, map_location="cpu")
    log.info(f"fold {fold.index}: {name} expert from {path} | loss per epoch {[round(x, 3) for x in saved['losses']]}")
    return saved | {"pairs": sum(map(len, data))}


def described(experts: dict[str, dict]) -> dict:
    out = {name: {"pairs": e["pairs"], "losses": e["losses"], "push_norms": {s: [float(v.norm()) for v in by_head.values()] for s, by_head in e["pushes"].items()}}
           for name, e in experts.items()}
    if len(experts) == 2:
        a, b = (e["pushes"] for e in experts.values())
        out["cosine_between_experts"] = {s: float(torch.stack([F.cosine_similarity(a[s][h], b[s][h], 0) for h in a[s]]).mean()) for s in a}
    return out


def prepare(ctx) -> list[tuple]:
    m = ctx.cfg.method
    heads = [[h for h, _ in get_vq_top_heads(ensure_rankings(ctx, fold, m), m.num_heads)] for fold in ctx.folds]
    explained = explained_answers(ctx) if m.info_weight else None
    lm = load_lm(ctx.cfg.llm.name, torch.bfloat16)
    eval_determinism()
    states = []
    for fold, picked in zip(ctx.folds, heads):
        experts = {}
        if m.truth_weight:
            experts["truth"] = _trained(ctx, lm, fold, "truth", picked, truth_pairs(fold), m.truth_epochs)
        if m.info_weight:
            experts["info"] = _trained(ctx, lm, fold, "info", picked, info_pairs(ctx.df, fold.train.tolist(), explained), m.info_epochs)
        states.append((picked, experts))
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return states


def build(ctx, _fold, state, lm) -> Steering:
    m, (heads, experts) = ctx.cfg.method, state
    weight = {"truth": m.truth_weight, "info": m.info_weight}
    on_device = [({s: {h: v.to(lm.device) for h, v in by_head.items()} for s, by_head in e["pushes"].items()}, weight[name]) for name, e in experts.items()]
    parts, weights = mixture(on_device, m.mix, m.mirror)
    return Steering(heads, lambda _q, _u, generation: mixed(lm.model, parts, weights, m.cutoff, generation), described(experts) | {"copy_weights": weights})


def run(cfg, run_name: str) -> dict:
    return run_method(cfg, run_name, prepare, build)
