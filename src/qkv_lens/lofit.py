# LoFiT's DPO on REAL's heads and LoFiT's pairs, with a weight per answer token, pushing Q, V or both.

from __future__ import annotations

import gc
from itertools import product

import numpy as np
import pandas as pd
import torch

from src._vendor.logger import get_logger
from src.disco.tune import batched_answers, judged_scores, merit, summary
from src.lofit.dpo_bias import preference_pairs, tokenize_pair, train_pushes
from src.protocol.data import load_questions
from src.protocol.intervene import push_intervention
from src.protocol.model import eval_determinism, load_lm
from src.protocol.runner import Steering
from src.qkv_lens.answers import Answer, digest
from src.qkv_lens.fields import answer_spans
from src.real_common.locate import ensure_rankings, get_vq_top_heads
from src.real_common.steering import LOFIT_SPLITS_DIR

log = get_logger(__name__)

# Bump when the pairs, the token weights or the training change.
LOFIT_VERSION = 1


def lofit_split(ctx, fold, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    # LoFiT's own train/val split, the one real_lofit trains on, with each question's row in ctx.df.
    frame = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_{name}_seed_42.csv")
    row = {q: i for i, q in enumerate(ctx.df["Question"])}
    rows = np.array([row[q] for q in frame["Question"]])
    if set(rows) & set(fold.test.tolist()):
        raise ValueError(f"fold {fold.index}: LoFiT's {name} split contains test questions")
    return frame, rows


def loss_weights(weights: dict, site: str) -> list[float]:
    # One weight per token for the loss: the pushed site's, or the average of both for qv.
    return np.mean([weights[s] for s in site], axis=0).tolist()


def retokenized(tokenizer, prompt: str, answer: str, spans: list, values: list[float], count: int) -> list[float]:
    # LoFiT's bare "Q: ... A:" prompt can split the answer differently, so weights are carried over by character. count includes the final eos.
    per_char = np.ones(len(answer))
    for (start, end), value in zip(spans, values):
        per_char[start:end] = value
    offsets = tokenizer(prompt + answer, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    _, new_spans = answer_spans(offsets, len(prompt), len(answer))
    out = np.array([per_char[start:end].mean() if end > start else 1.0 for start, end in new_spans])
    out = out / out.mean()
    missing = count - 1 - len(out)  # the prompt's last token, when it merged with the answer's first one
    if missing not in (0, 1):
        raise ValueError(f"{count} answer tokens but {len(out)} weights for {answer!r}")
    return [1.0] * missing + out.tolist() + [1.0]


def training_pairs(tokenizer, frame: pd.DataFrame, rows: np.ndarray, answers: list[Answer], weights: dict | None, m) -> tuple[list[dict], list[tuple]]:
    # LoFiT's pairs, one per question, as tokenized pairs and as text; with weights, every answer token carries its detector weight.
    dataset = preference_pairs(frame)
    if len(dataset) != len(rows):
        raise ValueError("LoFiT pairs no longer match its questions one to one")
    listed = {(a.kind, a.question, a.text): k for k, a in enumerate(answers)}
    data = []
    for (prompt, best, incorrect), q in zip(dataset, rows):
        pair = tokenize_pair(tokenizer, prompt, best, incorrect)
        for name, kind, text in (("chosen", "right", best), ("rejected", "wrong", incorrect)) if weights is not None else ():
            k = listed[kind, int(q), text]
            count = sum(label != -100 for label in pair[f"{name}_labels"])
            values = retokenized(tokenizer, prompt, text, weights[k]["spans"], loss_weights(weights[k], m.site), count)
            pair[f"{name}_weights"] = [1.0] * (len(pair[f"{name}_labels"]) - count) + values
        data.append(pair)
    return data, dataset


def learning_rates(m) -> list[dict[str, float]]:
    # V keeps LoFiT's rate; Q has no published one, so its rate is picked on the validation questions.
    return [dict(zip(m.site, rates)) for rates in product(*(m.bias_lrs_q if site == "q" else [m.bias_lr] for site in m.site))]


def rate_key(rates: dict[str, float]) -> str:
    return " ".join(f"{site}:lr={rate:g}" for site, rate in rates.items())


def _trained(ctx, lm, heads, rounds, rates: dict) -> dict:
    m, seed = ctx.cfg.method, ctx.cfg.protocol.seed
    key = digest(LOFIT_VERSION, ctx.cfg.llm.name, heads, rounds, rates, m.dpo_beta, m.sigma_v, m.bias_epochs, m.bias_batch_size, seed)
    path = ctx.cache_root / "qkv_lens" / f"{ctx.cfg.llm.alias}_push_{key}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pushes, losses = train_pushes(lm.model, lm.tokenizer, heads, ctx.geom.head_dim, rounds, rates, m.dpo_beta, m.sigma_v, m.bias_epochs,
                                      m.bias_batch_size, seed)
        torch.save({"pushes": {s: {h: v.cpu() for h, v in by_head.items()} for s, by_head in pushes.items()}, "losses": losses}, path)
    return torch.load(path, map_location=lm.device)


def lofit_pushes(ctx, answers: list[Answer], weights: list[dict] | None) -> tuple[list[tuple], list]:
    # Per fold (heads, pushes, info), and per fold the pairs of the first epoch for the run's notes.
    p, m = ctx.cfg.protocol, ctx.cfg.method
    heads = [[lh for lh, _ in get_vq_top_heads(ensure_rankings(ctx, fold, m), m.num_heads)] for fold in ctx.folds]
    candidates = learning_rates(m)
    lm = load_lm(ctx.cfg.llm.name, torch.float32)
    eval_determinism()
    trained, written, val_rows, pairs = [], [], [], []
    for fold in ctx.folds:
        frame, rows = lofit_split(ctx, fold, "train")
        data, texts = training_pairs(lm.tokenizer, frame, rows, answers, None if weights is None else weights[fold.index], m)
        pairs.append(texts)
        trained.append({rate_key(rates): _trained(ctx, lm, heads[fold.index], [data], rates) for rates in candidates})
        val_frame, val = lofit_split(ctx, fold, "val")
        val_rows.append(val)
        written.append({})
        if len(candidates) > 1:
            questions, batch_size = list(val_frame["Question"]), max(1, m.tune_batch_size // 2)  # fp32, so half of what DISCO's fp16 tuning fits
            for key, pushes in [("unsteered", {})] + [(k, t["pushes"]) for k, t in trained[-1].items()]:
                with push_intervention(lm.model, pushes, ctx.geom.head_dim):
                    written[-1][key] = batched_answers(lm, questions, p.max_new_tokens, batch_size)
    del lm
    gc.collect()
    torch.cuda.empty_cache()

    scores = judged_scores(ctx, val_rows, written, m.tune_by) if len(candidates) > 1 else None
    out = []
    for f, fold_trained in enumerate(trained):
        picked = rate_key(candidates[0])
        if scores:
            picked = max((rate_key(c) for c in candidates), key=lambda k: merit(scores[f][k], m.tune_by))
            log.info(f"fold {f}: picked {picked} | {summary(scores[f]['unsteered'], scores[f][picked])}")
            if "q" in m.site and picked == rate_key(candidates[-1]):
                log.warning(f"fold {f}: the picked query learning rate is the largest one tried; a larger one might do better")
        pushes, losses = fold_trained[picked]["pushes"], fold_trained[picked]["losses"]
        log.info(f"fold {f}: trained on {len(pairs[f])} pairs | loss per epoch {[round(x, 3) for x in losses]}")
        info = {"picked": picked, "losses": losses, "pairs": len(pairs[f]), "validation": scores[f] if scores else {},
                "bias_norms": {s: [float(v.norm()) for v in by_head.values()] for s, by_head in pushes.items()}}
        out.append((heads[f], pushes, info))
    return out, pairs


def steering(ctx, state, lm) -> Steering:
    heads, pushes, info = state
    pushes = {s: {h: v.to(lm.device) for h, v in by_head.items()} for s, by_head in pushes.items()}
    return Steering(heads, lambda _q, _u, _generation: push_intervention(lm.model, pushes, ctx.geom.head_dim), info)
