# Two trained pushes per head, one towards the truth and one towards saying more (docs/push_decomp.md).

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src._vendor.logger import get_logger
from src.common import Direction, Ranking, at_site, require
from src.direction.push_decomp_pairs import digest, explained_answers, info_pairs, joined_pairs, truth_pairs
from src.direction.push_decomp_train import PROMPTS, train_push
from src.protocol.model import eval_determinism, temporary_lm

log = get_logger(__name__)
# Bump when the training changes, so cached pushes are trained again.
TRAIN_VERSION = 3


@dataclass
class Settings:
    method: str = "push_decomp"
    truth_weight: float = 1.0
    info_weight: float = 1.0
    sites: str = "qv"
    prompt: str = "eval"
    joined: bool = False
    seed: int | None = None  # protocol.seed when left out; the explanations always use protocol.seed

    reason_tries: int = 3
    write_temperature: float = 1.0
    write_top_p: float = 0.9
    write_batch_size: int = 32

    truth_epochs: int = 5
    info_epochs: int = 3
    beta: float = 0.5
    sigma: float = 1e-3
    lr: float = 1e-2
    pair_batch_size: int = 8
    micro_batch_size: int = 8

    def validate(self) -> None:
        require(self.sites in ("q", "v", "qv"), f"direction.sites must be q, v or qv, got {self.sites!r}")
        require(self.prompt in PROMPTS, f"direction.prompt must be one of {PROMPTS}, got {self.prompt!r}")
        require(not self.joined or self.truth_weight == self.info_weight == 1, "direction.joined trains one push on both sets of pairs: leave truth_weight and info_weight at 1")
        require(min(self.truth_weight, self.info_weight) >= 0 and self.truth_weight + self.info_weight > 0,
                "direction.truth_weight and info_weight must be >= 0, and one of them > 0")
        require(self.reason_tries >= 2 and self.pair_batch_size >= 2, "direction.reason_tries and pair_batch_size must be >= 2")
        for name in ("write_batch_size", "truth_epochs", "info_epochs", "micro_batch_size"):
            require(getattr(self, name) >= 1, f"direction.{name} must be >= 1")
        for name in ("beta", "lr"):
            require(getattr(self, name) > 0, f"direction.{name} must be > 0")


def _trained(ctx, lm, fold, name: str, heads: dict[str, list], data: list, epochs: int, s: Settings) -> dict:
    seed, by_site = ctx.cfg.protocol.seed if s.seed is None else s.seed, list(heads.values())
    # One head list when every site shares it, as the pushes already in the cache are named.
    named = by_site[0] if all(picked == by_site[0] for picked in by_site) else heads
    key = digest(TRAIN_VERSION, ctx.cfg.llm.name, named, data, s.prompt, s.sites, s.beta, s.sigma, s.lr, epochs, s.pair_batch_size, seed)
    path = ctx.cache_root / "push_decomp" / f"{ctx.cfg.llm.alias}_{name}_{key}.pt"
    log.info(f"fold {fold.index}: {name} push, {sum(map(len, data))} pairs from {len(data)} questions, e.g. {data[0]}")
    if not path.exists():
        pushes, losses = train_push(lm, heads, ctx.geom.head_dim, data, s, epochs, seed, f"fold {fold.index}: training the {name} push")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pushes": {site: {h: v.cpu() for h, v in by_head.items()} for site, by_head in pushes.items()}, "losses": losses}, path)
    saved = torch.load(path, map_location="cpu")
    log.info(f"fold {fold.index}: {name} push from {path} | loss per epoch {[round(x, 3) for x in saved['losses']]}")
    return saved | {"pairs": sum(map(len, data))}


def described(trained: dict[str, dict]) -> dict:
    out = {name: {"pairs": t["pairs"], "losses": t["losses"], "push_norms": {s: [float(v.norm()) for v in by_head.values()] for s, by_head in t["pushes"].items()}}
           for name, t in trained.items()}
    if len(trained) == 2:
        a, b = (t["pushes"] for t in trained.values())
        out["cosine_between_pushes"] = {s: float(torch.stack([F.cosine_similarity(a[s][h], b[s][h], 0) for h in a[s]]).mean()) for s in a}
    return out


def compute(ctx, picked: list[Ranking], settings: Settings) -> list[Direction]:
    explained = explained_answers(ctx, settings) if settings.info_weight else None
    weights = {"truth": settings.truth_weight, "info": settings.info_weight}
    out = []
    # In LoFiT's prompt everything is as real_lofit trains, so fp32 without TF32. The evaluation's prompt is much longer, and bf16 keeps it fast.
    with temporary_lm(ctx.cfg.llm.name, torch.float32 if settings.prompt == "lofit" else torch.bfloat16) as lm:
        eval_determinism()
        # The run loop calls eval_determinism again before evaluating.
        torch.backends.cuda.matmul.allow_tf32 = False
        for fold, ranking in zip(ctx.folds, picked):
            heads, trained = {site: [h for h, _ in at_site(ranking, site)] for site in settings.sites}, {}
            truth = truth_pairs(fold, settings.prompt) if settings.truth_weight else []
            info = info_pairs(ctx.df, fold.train.tolist(), explained) if settings.info_weight else []
            if settings.joined:
                weights["joined"] = 1.0
                trained["joined"] = _trained(ctx, lm, fold, "joined", heads, joined_pairs(truth, info, settings.truth_epochs, settings.info_epochs), 1, settings)
            else:
                if truth:
                    trained["truth"] = _trained(ctx, lm, fold, "truth", heads, truth, settings.truth_epochs, settings)
                if info:
                    trained["info"] = _trained(ctx, lm, fold, "info", heads, info, settings.info_epochs, settings)
            out.append(Direction(list(dict.fromkeys(h for by_site in heads.values() for h in by_site)),
                                 [(t["pushes"], weights[name]) for name, t in trained.items()], described(trained)))
    return out
