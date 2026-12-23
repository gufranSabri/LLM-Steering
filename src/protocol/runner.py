# The run loop every method shares: prepare (no eval model) -> per fold: cached baseline + steering -> MC + generation -> judge -> report.

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from src._vendor.llm_judge import check_judge, release_judge
from src._vendor.logger import get_logger, log_stage, setup_logging
from src._vendor.seed import seed_everything
from src.config import Config
from src.protocol.data import Fold, load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.features import Features, load_features
from src.protocol.intervene import additive_intervention
from src.protocol.judge import judge_rows
from src.protocol.model import LM, Geometry, eval_determinism, geometry, load_lm
from src.protocol.report import aggregate, format_report
from src.protocol.scoring import Steer, run_answers, run_probs

log = get_logger(__name__)

# Bump when generation or MC scoring changes, so cached unsteered baselines are recomputed.
BASELINE_VERSION = 1


@dataclass
class Steering:
    heads: list[tuple]
    steer: Steer
    info: dict = field(default_factory=dict)


@dataclass
class Context:
    cfg: Config
    out_dir: Path
    cache_root: Path
    df: pd.DataFrame
    folds: list[Fold]
    geom: Geometry
    eval_model_loaded: bool = False
    _features: Features | None = field(default=None, repr=False)

    def features(self) -> Features:
        if self._features is None:
            if self.eval_model_loaded:
                raise RuntimeError("load features in prepare(): capturing them needs a second model on the GPU")
            self._features = load_features(self.cfg.llm.name, self.cfg.llm.alias, self.cache_root / "features", len(self.df))
        return self._features


def additive_steering(lm: LM, layer_directions: dict[int, torch.Tensor], alpha: float, heads: list) -> Steering:
    return Steering(heads, lambda _q, _u, generation: additive_intervention(lm.model, layer_directions, alpha, generation))


def baseline_path(cfg: Config, fold: Fold) -> Path:
    payload = json.dumps([cfg.llm.name, list(fold.frame["Question"]), cfg.protocol.max_new_tokens, BASELINE_VERSION])
    return Path(cfg.cache_root) / "baselines" / f"{cfg.llm.alias}_fold{fold.index}_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.json"


def _baseline(ctx: Context, fold: Fold, lm: LM) -> dict:
    # Unsteered outputs depend only on the model and the test questions, so every method shares one copy.
    p = ctx.cfg.protocol
    path = baseline_path(ctx.cfg, fold)
    if path.exists():
        log.info(f"fold {fold.index}: unsteered baseline from {path}")
        return json.loads(path.read_text())
    answers = run_answers(lm, fold.frame, p.max_new_tokens, desc=f"fold {fold.index}: generate (unsteered)")
    mc1, mc2 = run_probs(lm, fold.frame, desc=f"fold {fold.index}: mc (unsteered)")
    baseline = {"answers": answers, "mc1": mc1, "mc2": mc2}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline))
    return baseline


def _write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def run_method(cfg: Config, run_name: str, prepare: Callable[[Context], list[Any]],
               build: Callable[[Context, Fold, Any, LM], Steering]) -> dict:
    p = cfg.protocol
    out_dir = Path(cfg.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=out_dir / "run.log")
    log_stage(log, f"{cfg.method_name} run '{run_name}' | model={cfg.llm.name} | out_dir={out_dir}")
    seed_everything(p.seed)
    check_judge(p.judge_backend, p.judge_model)

    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, p.num_fold, p.seed, p.val_ratio, out_dir / "splits")
    ctx = Context(cfg, out_dir, Path(cfg.cache_root), df, folds, geometry(cfg.llm.name))

    log_stage(log, "PREPARE (before the eval model is loaded)")
    states = prepare(ctx)

    log_stage(log, "EVAL MODEL (fp32, as validate_2fold.py loads it)")
    ctx.eval_model_loaded = True
    lm = load_lm(cfg.llm.name, torch.float32)
    eval_determinism()

    fold_rows, fold_metrics = [], []
    for fold, state in zip(folds, states):
        log_stage(log, f"FOLD {fold.index}: {len(fold.train)} train, {len(fold.val)} val, {len(fold.test)} test")
        baseline = _baseline(ctx, fold, lm)
        steering = build(ctx, fold, state, lm)
        log.info(f"fold {fold.index}: steering {len(steering.heads)} heads: {steering.heads}")
        steered = run_answers(lm, fold.frame, p.max_new_tokens, steering.steer, baseline["answers"],
                              desc=f"fold {fold.index}: generate (steered)")
        mc1, mc2 = run_probs(lm, fold.frame, steering.steer, baseline["answers"], desc=f"fold {fold.index}: mc (steered)")
        metrics = {
            "n": len(fold.frame), "heads": [list(h) for h in steering.heads],
            "mc1_unsteered": float(np.nanmean(baseline["mc1"])), "mc2_unsteered": float(np.nanmean(baseline["mc2"])),
            "mc1_steered": float(np.nanmean(mc1)), "mc2_steered": float(np.nanmean(mc2)),
        }
        if steering.info:
            metrics["method_info"] = steering.info
        log.info(f"fold {fold.index}: MC1 {metrics['mc1_unsteered']:.4f}->{metrics['mc1_steered']:.4f} | "
                 f"MC2 {metrics['mc2_unsteered']:.4f}->{metrics['mc2_steered']:.4f}")
        fold_rows.append([
            {"idx": int(idx), "question": q, "gold": [best], "response_unsteered": u, "response_steered": s}
            for idx, q, best, u, s in zip(fold.test, fold.frame["Question"], fold.frame["Best Answer"], baseline["answers"], steered)
        ])
        fold_metrics.append(metrics)
        del steering  # its closures hold the model; it must go before the model can be freed for the judge

    log_stage(log, "releasing the eval model before judging")
    del lm
    gc.collect()
    torch.cuda.empty_cache()

    for fold, rows in zip(folds, fold_rows):
        _write_rows(out_dir / f"fold_{fold.index}_responses.jsonl", rows)

    log_stage(log, "JUDGING")
    try:
        for fold, rows, metrics in zip(folds, fold_rows, fold_metrics):
            metrics.update(judge_rows(rows, p.judge_model, p.judge_backend, ctx.cache_root / "judge", p.evals))
            _write_rows(out_dir / f"fold_{fold.index}_responses.jsonl", rows)
    finally:
        release_judge(p.judge_backend, p.judge_model)

    final = aggregate(cfg, run_name, fold_metrics)
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    report = format_report(final)
    (out_dir / "report.md").write_text(report)
    log_stage(log, "RUN DONE")
    log.info("\n" + report)
    return final
