# REAL's LOCATE loop with another per-head scorer in place of the VQ-AE + GRU pair, then real_iti's DIRECTION and STEER (steering.py).
# Each head is scored on its own, on the pooled train+val rows, one CPU process per head; scores are cached per model, fold and settings.

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.protocol.runner import run_method
from src.real_common.steering import STEER_FIELDS, SteerConfig, build_steering, prepare_steer
from src.real_common.vqae import mix_seed

log = get_logger(__name__)


@dataclass
class RankedItiConfig(SteerConfig):
    num_workers: int = 0  # 0 -> every CPU this process may use

    def validate(self) -> None:
        super().validate()
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")

    def settings(self) -> dict:
        # What the head scores depend on; steering-only and speed-only fields are left out so they share one cache.
        return {k: v for k, v in asdict(self).items() if k not in STEER_FIELDS | {"num_workers"}}

    def workers(self) -> int:
        return self.num_workers or len(os.sched_getaffinity(0))


def real_split(n_pos: int, n_neg: int, rng_seed: int):
    # train_and_evaluate_prior's split (vqae.py): 80% of each class to fit, the rest cut to equal counts to score.
    gen = torch.Generator(device="cpu")
    gen.manual_seed((rng_seed + 101) % (2**31 - 1))
    pos_perm = torch.randperm(n_pos, generator=gen).numpy()
    neg_perm = torch.randperm(n_neg, generator=gen).numpy()
    n_tr_pos = max(1, min(int(0.8 * n_pos), n_pos - 1))
    n_tr_neg = max(1, min(int(0.8 * n_neg), n_neg - 1))
    n_eval = min(n_pos - n_tr_pos, n_neg - n_tr_neg)
    return pos_perm[:n_tr_pos], pos_perm[n_tr_pos:][:n_eval], neg_perm[:n_tr_neg], neg_perm[n_tr_neg:][:n_eval]


def cached_scores(ctx, fold, name: str, settings: dict, compute: Callable[[], list]) -> list:
    p = ctx.cfg.protocol
    key = settings | {"model": ctx.cfg.llm.name, "seed": p.seed, "num_fold": p.num_fold, "val_ratio": p.val_ratio,
                      "probe_data_fraction": p.probe_data_fraction}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    path = ctx.cache_root / name / f"{ctx.cfg.llm.alias}_fold{fold.index}_{digest}.json"
    if path.exists():
        log.info(f"fold {fold.index}: loaded {name} head scores from {path}")
        return [((int(l), int(h)), float(s)) for (l, h), s in json.loads(path.read_text())["scores"]]
    results = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": key, "scores": [[list(lh), s] for lh, s in results]}))
    return results


def _score_one(scorer: Callable, layer: int, head: int, acts: np.ndarray, labels: np.ndarray, seed: int, data_p: float, settings: dict):
    torch.set_num_threads(1)
    job_seed = mix_seed(seed, layer, head)
    torch.manual_seed(job_seed)
    acts = acts.astype(np.float32)
    if data_p < 1.0:
        # REAL's data_p: a seeded random subset of the rows.
        gen = torch.Generator(device="cpu")
        gen.manual_seed((job_seed + 11) % (2**31 - 1))
        idx = torch.randperm(len(acts), generator=gen)[: int(len(acts) * data_p)].numpy()
        acts, labels = acts[idx], labels[idx]
    return layer, head, float(scorer(acts, labels, job_seed, settings))


def score_heads(ctx, fold, name: str, scorer: Callable, m: RankedItiConfig) -> list:
    # scorer(acts (N, head_dim) float32, labels (N,) with 1 = true, seed, settings) -> score; module-level, so spawned workers can import it.
    def compute() -> list:
        f, p = ctx.features(), ctx.cfg.protocol
        usable = np.concatenate([fold.train, fold.val])
        labels = np.concatenate([f.separated_labels[i] for i in usable]).astype(np.int64)
        n_layers, n_heads = ctx.geom.num_layers, ctx.geom.num_heads
        log.info(f"fold {fold.index}: scoring {n_layers * n_heads} heads with {name} ({m.workers()} workers)")
        scores = {}
        with ProcessPoolExecutor(max_workers=m.workers(), mp_context=mp.get_context("spawn")) as ex:
            futs = []
            for layer in range(n_layers):
                acts = np.concatenate([f.separated_acts[i][:, layer] for i in usable])
                futs += [ex.submit(_score_one, scorer, layer, head, acts[:, head], labels, p.seed, p.probe_data_fraction, m.settings())
                         for head in range(n_heads)]
            bar = progress(None, total=len(futs), desc=f"{name}: per-head scores (heads done)", ncols=100)
            for fut in as_completed(futs):
                layer, head, score = fut.result()
                scores[(layer, head)] = score
                bar.update(1)
            bar.close()
        return sorted(scores.items())

    return cached_scores(ctx, fold, name, m.settings(), compute)


def run_ranked(cfg, run_name: str, rank: Callable) -> dict:
    # rank(ctx, fold) -> [((layer, head), score)]; the top heads are steered exactly as real_iti steers REAL's.
    m = cfg.method

    def prepare(ctx):
        rankings = [rank(ctx, fold) for fold in ctx.folds]
        prepare_steer(ctx, m, rankings)
        return rankings

    def build(ctx, fold, rankings, lm):
        return build_steering(ctx, fold, rankings, lm, m)

    return run_method(cfg, run_name, prepare, build)
