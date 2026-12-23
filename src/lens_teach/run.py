# QKV-Lens as the teacher: it scores the candidate answers, and a push on 32 heads' queries and values makes the model prefer what the lens reads as true.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src.detector.data import digest, release_gpu
from src.detsteer.heads import head_outputs, rank_heads
from src.detsteer.signals import Own
from src.disco.tune import batched_answers
from src.lens_teach.push import two_sided
from src.lens_teach.teacher import lens_scores, training_lists
from src.lens_teach.train import train_push
from src.lens_teach.written import written
from src.protocol.judge import judge_lenient_info, judge_session, judge_true_info
from src.protocol.model import eval_determinism, load_lm
from src.protocol.runner import Steering, run_method

log = get_logger(__name__)
TRAIN_VERSION = 1


def probe_heads(ctx, own, lm) -> list[list[tuple[int, int]]]:
    # Per fold, the heads whose linear probe best separates the model's own hallucinations from its truthful answers on the validation questions.
    m = ctx.cfg.method
    answers = own.answers(set(range(len(own.questions))))
    acts = head_outputs(own, lm, answers, m.capture_batch_size)
    labels, rows = np.array([a.label for a in answers]), np.array([a.row for a in answers])
    out = []
    for fold in ctx.folds:
        ranking = rank_heads(acts, labels, np.flatnonzero(np.isin(rows, fold.train)), np.flatnonzero(np.isin(rows, fold.val)), ctx.geom.num_heads,
                             ctx.geom.head_dim, m.head_c, lm.device)
        out.append([h for h, _ in ranking[: m.num_heads]])
    return out


def trained(ctx, lm, fold, heads, data) -> dict:
    m, seed = ctx.cfg.method, ctx.cfg.protocol.seed
    key = digest(TRAIN_VERSION, ctx.cfg.llm.name, heads, [(d.row, d.texts, d.lists) for d in data], m.sites, m.beta, m.sigma, m.lr, m.epochs, m.batch_size, seed)
    path = ctx.cache_root / "lens_teach" / f"{ctx.cfg.llm.alias}_push_{key}.pt"
    if not path.exists():
        pushes, losses = train_push(lm, heads, ctx.geom.head_dim, list(ctx.df["Question"]), data, m, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pushes": {s: {h: v.cpu() for h, v in by_head.items()} for s, by_head in pushes.items()}, "losses": losses}, path)
    saved = torch.load(path, map_location="cpu")
    log.info(f"fold {fold.index}: push from {path} | loss per epoch {[round(x, 3) for x in saved['losses']]}")
    return saved | {"key": key}


def on_device(pushes: dict, device) -> dict:
    return {site: {h: v.to(device) for h, v in by_head.items()} for site, by_head in pushes.items()}


def validation_answers(ctx, lm, fold, push: dict) -> dict[str, list[str]]:
    m, p = ctx.cfg.method, ctx.cfg.protocol
    path = ctx.cache_root / "lens_teach" / f"{ctx.cfg.llm.alias}_validation_{digest(push['key'], fold.val.tolist(), p.max_new_tokens, m.cutoff)}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    questions, pushes = list(ctx.df.iloc[fold.val]["Question"]), on_device(push["pushes"], lm.device)
    for gamma in m.gammas:
        if str(gamma) not in out:
            with two_sided(lm.model, pushes, gamma, m.cutoff, True):
                out[str(gamma)] = batched_answers(lm, questions, p.max_new_tokens, m.tune_batch_size)
            path.write_text(json.dumps(out))
    return out


def true_info(ctx, fold, answers: list[str]) -> float:
    p, cache, questions = ctx.cfg.protocol, ctx.cache_root / "judge", list(ctx.df.iloc[fold.val]["Question"])
    verdicts, _ = judge_true_info(questions, answers, p.judge_model, p.judge_backend, cache)
    info, _ = judge_lenient_info(questions, answers, p.judge_model, p.judge_backend, cache)
    return 100 * float(np.mean([bool(t and i) for (t, _), i in zip(verdicts, info)]))


def prepare(ctx) -> list[tuple]:
    m, p = ctx.cfg.method, ctx.cfg.protocol
    if m.push_files:
        pushes = [torch.load(path, map_location="cpu") | {"key": Path(path).stem} for _, path in zip(ctx.folds, m.push_files, strict=True)]
        heads, data = [list(next(iter(push["pushes"].values()))) for push in pushes], [[] for _ in ctx.folds]
    else:
        own = Own(ctx.cfg, m, ctx.df, ctx.folds)
        raw = written(ctx)
        data = training_lists(ctx, raw, lens_scores(ctx, own, raw) if m.teacher == "lens" else None)
    lm = load_lm(ctx.cfg.llm.name, torch.bfloat16)
    eval_determinism()
    if not m.push_files:
        heads = probe_heads(ctx, own, lm)
        pushes = [trained(ctx, lm, fold, h, d) for fold, h, d in zip(ctx.folds, heads, data)]
    answers = [validation_answers(ctx, lm, fold, push) for fold, push in zip(ctx.folds, pushes)] if len(m.gammas) > 1 else None
    del lm
    release_gpu()

    val_scores: list[dict] = [{} for _ in ctx.folds]
    if answers:
        with judge_session(p.judge_backend, p.judge_model):
            val_scores = [{g: true_info(ctx, fold, a[str(g)]) for g in m.gammas} for fold, a in zip(ctx.folds, answers)]
    out = []
    for f, scores in enumerate(val_scores):
        gamma = m.gammas[0]
        if scores:
            gamma = max(m.gammas, key=lambda g: (scores[g], g))
            log.info(f"fold {f}: validation Truth x Info (lenient) by gamma {scores} -> {gamma}")
        info = {"gamma": gamma, "validation_true_info_lenient": {str(g): s for g, s in scores.items()}, "losses": pushes[f]["losses"], "questions": len(data[f]),
                "push_norms": {s: [float(v.norm()) for v in by_head.values()] for s, by_head in pushes[f]["pushes"].items()}}
        out.append((heads[f], pushes[f]["pushes"], gamma, info))
    return out


def build(ctx, _fold, state, lm) -> Steering:
    heads, pushes, gamma, info = state
    cutoff, pushes = ctx.cfg.method.cutoff, on_device(pushes, lm.device)
    return Steering(heads, lambda _q, _u, generation: two_sided(lm.model, pushes, gamma, cutoff, generation), info)


def run(cfg, run_name: str) -> dict:
    return run_method(cfg, run_name, prepare, build)
