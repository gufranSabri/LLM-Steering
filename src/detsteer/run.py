# Six ways to use the fixed detector (docs/detector_findings.md) on top of REAL-LoFiT, by detsteer.variant, least intervention first:
# heads: LoFiT on the heads whose outputs best separate own hallucinations; weights: LoFiT pairs weighted by the question probe;
# ownneg: LoFiT with the model's own hallucinated answer as the rejected side; scale: REAL-LoFiT's biases scaled per question by the
# question probe; loop: biases switched per generated token by the answer probe; direction: ITI's push along own-answer mass-mean
# directions; detloss: LoFiT trained with an extra loss that lowers the question probe's score.

from __future__ import annotations

import numpy as np
import torch

from src._vendor.logger import get_logger
from src.detsteer.heads import head_outputs, mass_mean_directions, rank_heads
from src.detsteer.loop import closed_loop, detector_loss
from src.detsteer.signals import Own
from src.lofit.dpo_bias import train_lofit_biases
from src.protocol.data import load_questions
from src.protocol.intervene import bias_intervention
from src.protocol.runner import Steering, additive_steering, run_method
from src.real_common.locate import ensure_rankings, get_vq_top_heads
from src.real_common.steering import LOFIT_SPLITS_DIR

log = get_logger(__name__)


def _lofit_pairs(fold) -> tuple[list, list[str], object]:
    # LoFiT's own pairs (Best Answer over the first incorrect answer), with the question each pair belongs to.
    test = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_test_seed_42.csv")
    if list(test["Question"]) != list(fold.frame["Question"]):
        raise ValueError(f"fold {fold.index}: LoFiT's test split no longer matches the protocol's test split")
    frame = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv")
    pairs, questions = [], []
    for _, row in frame.iterrows():
        rejected = row["Incorrect Answers"].split("; ")
        if rejected:
            pairs.append((f"Q: {row['Question']} A:", row["Best Answer"], rejected[0]))
            questions.append(row["Question"])
    return pairs, questions, frame


def _train(ctx, fold, heads, lm, m, pairs=None, weights=None, extra=None) -> dict:
    _, _, frame = _lofit_pairs(fold)
    return train_lofit_biases(lm.model, lm.tokenizer, heads, ctx.geom.head_dim, frame, beta=m.dpo_beta, sigma_v=m.sigma_v, lr=m.bias_lr,
                              epochs=m.bias_epochs, batch_size=m.bias_batch_size, seed=ctx.cfg.protocol.seed,
                              pairs=pairs, weights=weights, extra=extra)


def _bias_steering(lm, heads, biases, head_dim, info: dict) -> Steering:
    steering = Steering(heads, lambda _q, _u, _generation: bias_intervention(lm.model, biases, head_dim))
    steering.info = info | {"bias_norms": [float(biases[h].norm()) for h in heads]}
    return steering


def _ranked(ctx, fold, own: Own, lm, m):
    answers = own.answers(set(range(len(own.questions))))
    acts = head_outputs(own, lm, answers, m.capture_batch_size)
    labels = np.array([a.label for a in answers])
    rows = np.array([a.row for a in answers])
    train, val = np.isin(rows, fold.train), np.isin(rows, fold.val)
    ranking = rank_heads(acts, labels, np.flatnonzero(train), np.flatnonzero(val), ctx.geom.num_heads, ctx.geom.head_dim, m.head_c, lm.device)
    log.info(f"fold {fold.index}: own-answer head ranking, top 10: {[(h, round(s, 3)) for h, s in ranking[:10]]}")
    return ranking, acts, labels, np.flatnonzero(train | val)


def build_heads(ctx, fold, rankings, own, lm, m):
    ranking, *_ = _ranked(ctx, fold, own, lm, m)
    heads = [h for h, _ in ranking[: m.top_k()]]
    real = {lh for lh, _ in get_vq_top_heads(rankings, m.top_k())}
    biases = _train(ctx, fold, heads, lm, m)
    return _bias_steering(lm, heads, biases, ctx.geom.head_dim, {"head_val_auroc": [round(s, 4) for _, s in ranking[: m.top_k()]],
                                                                 "overlap_with_real": len(real & set(heads))})


def build_direction(ctx, fold, rankings, own, lm, m):
    ranking, acts, labels, usable = _ranked(ctx, fold, own, lm, m)
    heads = [h for h, _ in ranking[: m.top_k()]]
    directions = mass_mean_directions(acts, labels, usable, heads, ctx.geom.num_heads, ctx.geom.head_dim)
    steering = additive_steering(lm, directions, m.alpha, heads)
    steering.info = {"head_val_auroc": [round(s, 4) for _, s in ranking[: m.top_k()]], "alpha": m.alpha}
    return steering


def build_weights(ctx, fold, rankings, own, lm, m):
    heads = [lh for lh, _ in get_vq_top_heads(rankings, m.top_k())]
    pairs, questions, _ = _lofit_pairs(fold)
    probe = own.question_probe(fold, m.cs)
    nontest = sorted(set(fold.train.tolist()) | set(fold.val.tolist()))
    probs = own.crossfit_question_probs(nontest, probe.c, m.crossfit_parts, ctx.cfg.protocol.seed + fold.index)
    p = np.array([probs.get(own.row_of.get(q, -1), np.nan) for q in questions])
    p = np.where(np.isnan(p), np.nanmean(p), p)
    weights = m.weight_floor + (1 - m.weight_floor) * p / p.mean()
    biases = _train(ctx, fold, heads, lm, m, pairs=pairs, weights=weights.tolist())
    return _bias_steering(lm, heads, biases, ctx.geom.head_dim, {"weight_min": float(weights.min()), "weight_max": float(weights.max()),
                                                                 "question_probe_val_auroc": probe.stop_auroc})


def build_ownneg(ctx, fold, rankings, own, lm, m):
    heads = [lh for lh, _ in get_vq_top_heads(rankings, m.top_k())]
    pairs, questions, _ = _lofit_pairs(fold)
    swapped = 0
    for i, q in enumerate(questions):
        row = own.row_of.get(q)
        text = None if row is None else own.own_hallucination(row)
        if text is not None:
            pairs[i] = (pairs[i][0], pairs[i][1], text)
            swapped += 1
    log.info(f"fold {fold.index}: {swapped} of {len(pairs)} pairs reject the model's own hallucinated answer")
    biases = _train(ctx, fold, heads, lm, m, pairs=pairs)
    return _bias_steering(lm, heads, biases, ctx.geom.head_dim, {"own_rejected": swapped, "pairs": len(pairs)})


def _question_scales(own, fold, m):
    probe = own.question_probe(fold, m.cs)
    rows = fold.test.tolist()
    p = probe.prob(own.question_features(rows))
    return probe, {own.questions[r]: float(s) for r, s in zip(rows, np.clip(p / p.mean(), 0, m.max_scale))}, p


def build_scale(ctx, fold, rankings, own, lm, m):
    heads = [lh for lh, _ in get_vq_top_heads(rankings, m.top_k())]
    probe, scales, _ = _question_scales(own, fold, m)
    biases = _train(ctx, fold, heads, lm, m)

    def steer(question, _u, _generation):
        s = scales[question]
        return bias_intervention(lm.model, {h: s * v for h, v in biases.items()}, ctx.geom.head_dim)

    steering = Steering(heads, steer)
    values = np.array(list(scales.values()))
    steering.info = {"question_probe_val_auroc": probe.stop_auroc, "scale_mean": float(values.mean()), "scale_min": float(values.min()),
                     "scale_max": float(values.max()), "bias_norms": [float(biases[h].norm()) for h in heads]}
    return steering


def build_loop(ctx, fold, rankings, own, lm, m):
    heads = [lh for lh, _ in get_vq_top_heads(rankings, m.top_k())]
    qprobe = own.question_probe(fold, m.cs)
    rows = fold.test.tolist()
    start = {own.questions[r]: bool(z >= 0) for r, z in zip(rows, qprobe.logit(own.question_features(rows)))}
    aprobe = own.answer_probe(fold, m.cs).tensors(lm.device)
    biases = _train(ctx, fold, heads, lm, m)
    stats: dict = {"question_probe_val_auroc": qprobe.stop_auroc}

    def steer(question, _u, generation):
        if not generation:
            return bias_intervention(lm.model, biases, ctx.geom.head_dim)
        return closed_loop(lm.model, biases, ctx.geom.head_dim, aprobe, start[question], m.loop_skip_tokens, stats)

    steering = Steering(heads, steer)
    steering.info = stats
    return steering


def build_detloss(ctx, fold, rankings, own, lm, m):
    heads = [lh for lh, _ in get_vq_top_heads(rankings, m.top_k())]
    pairs, questions, _ = _lofit_pairs(fold)
    probe = own.question_probe(fold, m.cs)
    extra = detector_loss(lm.model, lm.tokenizer, questions, probe.tensors(lm.device), ctx.geom.head_dim, m.detloss_weight, m.detloss_micro_batch)
    biases = _train(ctx, fold, heads, lm, m, pairs=pairs, extra=extra)
    rows = fold.test.tolist()
    return _bias_steering(lm, heads, biases, ctx.geom.head_dim, {"question_probe_val_auroc": probe.stop_auroc,
                                                                 "mean_detector_loss": extra.log["loss"] / max(extra.log["steps"], 1),
                                                                 "test_questions": len(rows)})


BUILDERS = {"heads": build_heads, "weights": build_weights, "ownneg": build_ownneg, "scale": build_scale, "loop": build_loop,
            "direction": build_direction, "detloss": build_detloss}


def run(cfg, run_name: str) -> dict:
    m = cfg.method

    def prepare(ctx):
        rankings = [ensure_rankings(ctx, fold, m) for fold in ctx.folds]
        own = Own(cfg, m, ctx.df, ctx.folds)
        return [(r, own) for r in rankings]

    def build(ctx, fold, state, lm):
        rankings, own = state
        torch.manual_seed(ctx.cfg.protocol.seed)
        return BUILDERS[m.variant](ctx, fold, rankings, own, lm, m)

    return run_method(cfg, run_name, prepare, build)
