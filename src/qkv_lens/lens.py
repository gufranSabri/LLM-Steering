# Token weights: how much each token of an answer moved QKV-Lens's verdict on it, separately for Q and V.
# Every answer is weighted by a detector that was trained without any answer to the same question.

from __future__ import annotations

import gc
import json

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.qkv_hooks import read_geometry
from src.disco.config import SITES
from src.protocol.model import load_lm
from src.qkv_lens.answers import Answer, digest
from src.qkv_lens.detector import auroc, predict, site_scaling, token_attribution, train_detector
from src.qkv_lens.fields import answer_activations

log = get_logger(__name__)

# Bump when the fields, the detector or the weighting change.
WEIGHTS_VERSION = 1
DETECTOR_SETTINGS = ("parts", "embed_dim", "lstm_hidden", "dropout", "detector_lr", "projection_lr_scale", "weight_decay", "detector_epochs",
                     "lr_decay_start", "patience", "detector_batch_size", "ig_steps", "weight_mix")


def capture_fields(ctx, answers: list[Answer], used: list[int]) -> tuple[list[torch.Tensor], list[list]]:
    # One field per used answer: (tokens, site, layer, segment), each segment the mean over one head's width.
    lm = load_lm(ctx.cfg.llm.name, torch.float16)
    segments = read_geometry(lm.model).n_heads
    question = ctx.df["Question"].to_numpy()
    fields, spans = [None] * len(used), [None] * len(used)
    items = [(question[answers[k].question], answers[k].text) for k in used]
    for i, token_spans, activations in answer_activations(lm, items, ctx.cfg.method.capture_batch_size, "QKV-Lens fields"):
        fields[i] = torch.stack([activations[site].float().unflatten(-1, (segments, -1)).mean(-1) for site in SITES], 1).half().cpu()
        spans[i] = token_spans
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return fields, spans


def to_weights(attribution: np.ndarray, kind: str, mix: float) -> np.ndarray:
    # Tokens that moved the verdict towards the answer's label share the weight; each answer's weights average 1.
    share = np.clip(attribution if kind == "wrong" else -attribution, 0, None)
    total = share.sum(0, keepdims=True)
    share = np.where(total > 0, share * len(share) / np.where(total > 0, total, 1), 1.0)
    return 1 - mix + mix * share


def question_parts(questions: np.ndarray, parts: int, seed: int) -> list[np.ndarray]:
    return np.array_split(np.random.default_rng(seed).permutation(questions), parts)


def within_question_accuracy(question: np.ndarray, wrong: np.ndarray, scores: np.ndarray) -> float:
    # How often a wrong answer scores above a right answer to the same question, averaged over questions that have both.
    rates = []
    for q in np.unique(question):
        bad, good = scores[(question == q) & (wrong == 1)], scores[(question == q) & (wrong == 0)]
        if len(bad) and len(good):
            rates.append(auroc([1] * len(bad) + [0] * len(good), np.concatenate([bad, good])))
    return float(np.mean(rates)) if rates else float("nan")


def weigh_fold(fields: list[torch.Tensor], answers: list[Answer], used: list[int], questions: np.ndarray, m, seed: int, device):
    # fields[i] belongs to answers[used[i]]. Returns ({i: weights}, {i: score}, per-part AUROC) for the answers to `questions`.
    question = np.array([answers[k].question for k in used])
    label = np.array([int(answers[k].kind == "wrong") for k in used])
    parts = question_parts(questions, m.parts, seed)
    weights, scores, aurocs = {}, {}, []
    for p in range(m.parts):
        held, stop = (np.flatnonzero(np.isin(question, parts[(p + shift) % m.parts])) for shift in (0, 1))
        train = np.flatnonzero(np.isin(question, np.concatenate([parts[(p + shift) % m.parts] for shift in range(2, m.parts)])))
        if not len(held):
            continue
        if len(set(label[train])) < 2 or not len(stop):
            raise RuntimeError("too few right and wrong answers to train the detector on")
        mean, std = site_scaling([fields[i] for i in train])
        scaled = lambda idx: [(fields[i].float() - mean) / std for i in idx]  # noqa: E731
        detector = train_detector(scaled(train), label[train].tolist(), scaled(stop), label[stop].tolist(), m, seed + p, device)
        held_fields = scaled(held)
        held_scores = predict(detector, held_fields, device)
        for i, s, a in zip(held, held_scores, token_attribution(detector, held_fields, m.ig_steps, device)):
            scores[int(i)], weights[int(i)] = float(s), to_weights(a, answers[used[i]].kind, m.weight_mix)
        aurocs.append(auroc(label[held].tolist(), held_scores))
        del detector
        torch.cuda.empty_cache()
    return weights, scores, aurocs


def lens_weights(ctx, answers: list[Answer]) -> tuple[list[dict[int, dict]], dict]:
    # (per fold {position in answers: {"spans": [(start, end)], "q": [...], "v": [...], "score": ...}}, report)
    m = ctx.cfg.method
    key = digest(WEIGHTS_VERSION, ctx.cfg.llm.name, [(a.question, a.text, a.kind) for a in answers], {k: getattr(m, k) for k in DETECTOR_SETTINGS},
                 ctx.cfg.protocol.seed, [np.concatenate([f.train, f.val]).tolist() for f in ctx.folds])
    path = ctx.cache_root / "qkv_lens" / f"{ctx.cfg.llm.alias}_weights_{key}.json"
    if not path.exists():
        used = list(range(len(answers)))
        fields, spans = capture_fields(ctx, answers, used)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out, report = [], {}
        for fold in ctx.folds:
            # The fold's test questions never reach its detectors.
            questions = np.concatenate([fold.train, fold.val])
            weights, scores, aurocs = weigh_fold(fields, answers, used, questions, m, ctx.cfg.protocol.seed, device)
            ids = sorted(scores)
            report[f"fold_{fold.index}"] = {
                "answers": len(ids), "auroc": float(np.nanmean(aurocs)), "auroc_per_part": aurocs,
                "within_question": within_question_accuracy(*(np.array(x) for x in zip(*((answers[used[i]].question, int(answers[used[i]].kind == "wrong"), scores[i]) for i in ids)))),
                "top_token_share": {s: float(np.mean([weights[i][:, c].max() / weights[i][:, c].sum() for i in ids])) for c, s in enumerate(SITES)},
            }
            log.info(f"fold {fold.index}: QKV-Lens on unseen questions: AUROC {report[f'fold_{fold.index}']['auroc']:.3f}, "
                     f"wrong above right within a question {report[f'fold_{fold.index}']['within_question']:.3f}")
            out.append({used[i]: {"spans": spans[i], "score": scores[i]} | {s: w[:, c].round(4).tolist() for c, s in enumerate(SITES)}
                        for i, w in weights.items()})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"weights": out, "report": report}))
    data = json.loads(path.read_text())
    return [{int(k): v for k, v in fold.items()} for fold in data["weights"]], data["report"]
