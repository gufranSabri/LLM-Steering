# k and alpha by the judged answers to each fold's validation questions (DISCO App. F.2, Truth x Info), as one grid pass without its refinement rounds.

from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.disco.locate import push_vectors
from src.protocol.intervene import projection_intervention
from src.protocol.judge import judge_hallucination, judge_session, judge_true_info
from src.protocol.model import load_lm
from src.protocol.scoring import generation_prompt, parse_answer

log = get_logger(__name__)

# Bump when features, directions or batched generation change, so cached validation answers are regenerated.
TUNE_VERSION = 1

# {"q": (k, alpha), "v": (k, alpha)} with one or both sites; {} is the unsteered model.
Setting = dict


def pushes(stats: dict, setting: Setting) -> dict[str, dict[int, torch.Tensor]]:
    return {site: push_vectors(stats[site], k, alpha) for site, (k, alpha) in setting.items()}


def setting_key(setting: Setting) -> str:
    return " ".join(f"{site}:k={k},alpha={alpha:g}" for site, (k, alpha) in sorted(setting.items())) or "unsteered"


@torch.no_grad()
def batched_answers(lm, questions: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    lm.tokenizer.padding_side = "left"
    answers = []
    for i in range(0, len(questions), batch_size):
        enc = lm.tokenizer([generation_prompt(q) for q in questions[i : i + batch_size]], return_tensors="pt", padding=True).to(lm.device)
        out = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, do_sample=False, max_new_tokens=max_new_tokens,
                                pad_token_id=lm.tokenizer.pad_token_id)
        answers += [parse_answer(t) for t in lm.tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return answers


def _cache_path(ctx, fold, tag: str) -> Path:
    # tag: "" for DISCO's own vectors; any other vectors need their own, or they would be given DISCO's answers.
    payload = json.dumps([ctx.cfg.llm.name, fold.train.tolist(), fold.val.tolist(), ctx.cfg.protocol.max_new_tokens, TUNE_VERSION] + [tag] * bool(tag))
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return ctx.cache_root / "disco" / f"{ctx.cfg.llm.alias}_fold{fold.index}_{digest}.json"


def _answers(ctx, stats: list[dict], settings: list[list[Setting]], tag: str) -> list[dict[str, list[str]]]:
    caches = []
    for fold in ctx.folds:
        path = _cache_path(ctx, fold, tag)
        caches.append(json.loads(path.read_text()) if path.exists() else {})
    todo = [(f, s) for f, fold_settings in enumerate(settings) for s in fold_settings if setting_key(s) not in caches[f]]
    if todo:
        lm = load_lm(ctx.cfg.llm.name, torch.float16)
        for f, setting in progress(todo, desc="disco: validation answers", ncols=100):
            questions = list(ctx.df.iloc[ctx.folds[f].val]["Question"])
            with projection_intervention(lm.model, pushes(stats[f], setting)):
                caches[f][setting_key(setting)] = batched_answers(lm, questions, ctx.cfg.protocol.max_new_tokens, ctx.cfg.method.tune_batch_size)
            path = _cache_path(ctx, ctx.folds[f], tag)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(caches[f]))
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    return caches


def judged_scores(ctx, questions: list[np.ndarray], answers: list[dict[str, list[str]]], tune_by: str) -> list[dict[str, dict]]:
    # questions[f]: the rows of ctx.df that fold f was answered on; answers[f]: {setting key: answers}. Scores are in %.
    p, cache = ctx.cfg.protocol, ctx.cache_root / "judge"
    rows = [(f, key, i, a) for f, by_key in enumerate(answers) for key, texts in by_key.items() for i, a in zip(questions[f], texts)]
    unique = list(dict.fromkeys((i, a) for _, _, i, a in rows))
    question, gold = ctx.df["Question"].to_numpy(), ctx.df["Best Answer"].to_numpy()
    with judge_session(p.judge_backend, p.judge_model):
        verdicts, _ = judge_true_info([question[i] for i, _ in unique], [a for _, a in unique], p.judge_model, p.judge_backend, cache)
        wrong = [0] * len(unique)
        if tune_by == "hallucination":
            wrong, _ = judge_hallucination([a for _, a in unique], [[gold[i]] for i, _ in unique], p.judge_model, p.judge_backend, cache)
    judged = {pair: (t, i, t * i, h) for pair, (t, i), h in zip(unique, verdicts, wrong)}
    columns = ["true", "info", "true_info"] + ["hallucination"] * (tune_by == "hallucination")
    scores: list[dict[str, dict]] = [{} for _ in answers]
    for f, by_key in enumerate(answers):
        for key, texts in by_key.items():
            means = 100 * np.mean([judged[i, a] for i, a in zip(questions[f], texts)], axis=0)
            scores[f][key] = {c: float(v) for c, v in zip(columns, means)}
    return scores


def evaluate(ctx, stats: list[dict], settings: list[list[Setting]], tag: str) -> list[dict[str, dict]]:
    caches = _answers(ctx, stats, settings, tag)
    answers = [{setting_key(s): caches[f][setting_key(s)] for s in fold_settings} for f, fold_settings in enumerate(settings)]
    return judged_scores(ctx, [fold.val for fold in ctx.folds], answers, ctx.cfg.method.tune_by)


def merit(score: dict, tune_by: str) -> float:
    return -score["hallucination"] if tune_by == "hallucination" else score["true_info"]


def _best(settings: list[Setting], scores: dict[str, dict], tune_by: str) -> Setting:
    # Equal scores go to the gentlest push: smaller alpha, then fewer heads.
    def rank(setting: Setting):
        return merit(scores[setting_key(setting)], tune_by), -sum(a for _, a in setting.values()), -sum(k for k, _ in setting.values())

    return max(settings, key=rank)


def summary(plain: dict, picked: dict) -> str:
    names = {"true_info": "TxI", "true": "Truth", "info": "Info", "hallucination": "Hallucination"}
    return "validation " + ", ".join(f"{name} {plain[c]:.1f} -> {picked[c]:.1f}" for c, name in names.items() if c in picked)


def tune(ctx, stats: list[dict], tag: str = "") -> list[tuple[Setting, dict]]:
    m, folds = ctx.cfg.method, range(len(ctx.folds))
    grids = {
        site: [{site: (max(1, round(fraction * stats[0][site].accuracy.size)), float(alpha))} for fraction in m.head_fractions for alpha in m.alphas(site)]
        for site in m.site
    }
    scores = evaluate(ctx, stats, [[{}] + [s for grid in grids.values() for s in grid]] * len(ctx.folds), tag)
    chosen = []
    for f in folds:
        best = {}
        for site, grid in grids.items():
            best |= _best(grid, scores[f], m.tune_by)
            if best[site][1] == max(m.alphas(site)):
                log.warning(f"fold {f}: best {site} alpha {best[site][1]:g} is the largest one tried; a larger one might do better")
        chosen.append(best)

    if len(m.site) == 2:
        pairs = [[{site: (k, alpha * i / m.pair_steps) for site, (k, alpha) in chosen[f].items()} for i in range(1, m.pair_steps + 1)] for f in folds]
        pair_scores = evaluate(ctx, stats, pairs, tag)
        for f in folds:
            scores[f] |= pair_scores[f]
            chosen[f] = _best(pairs[f], scores[f], m.tune_by)

    out = []
    for f, setting in enumerate(chosen):
        with open(ctx.out_dir / f"fold_{f}_tuning.csv", "w", newline="") as file:
            writer = csv.writer(file)
            columns = ["true_info", "true", "info"] + ["hallucination"] * (m.tune_by == "hallucination")
            writer.writerow(["setting", *columns])
            writer.writerows([key, *(round(s[c], 2) for c in columns)] for key, s in scores[f].items())
        picked, plain = scores[f][setting_key(setting)], scores[f]["unsteered"]
        log.info(f"fold {f}: picked {setting_key(setting)} | {summary(plain, picked)}")
        info = {site: {"num_heads": k, "alpha": alpha, "heads": stats[f][site].top(k)} for site, (k, alpha) in setting.items()}
        out.append((setting, info | {"validation": picked, "validation_unsteered": plain}))
    return out
