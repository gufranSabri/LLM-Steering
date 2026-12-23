# Picks the number of heads k and the strength alpha per fold by the judged answers to its validation questions (DISCO App. F.2, one grid pass without its refinement rounds).

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.common import SITES, Direction, Pushes, Ranking, at_site, require
from src.protocol.judge import judge_hallucination, judge_session, judge_true_info
from src.protocol.model import temporary_lm
from src.protocol.scoring import Steer, generation_prompt, parse_answer

log = get_logger(__name__)

# Bump when features, directions or batched generation change, so cached validation answers are regenerated.
TUNE_VERSION = 1
TUNE_BY = ("true_info", "hallucination")

# {site: (k, alpha)}; {} is the unsteered model.
Setting = dict


@dataclass
class Settings:
    by: str = "true_info"
    head_fractions: list[float] = field(default_factory=lambda: [0.046875, 0.2734375, 0.5, 0.75, 1.0])
    alphas: dict[str, list[float]] = field(default_factory=dict)
    pair_steps: int = 10
    batch_size: int = 32

    def validate(self) -> None:
        require(self.by in TUNE_BY, f"tune.by must be one of {TUNE_BY}, got {self.by!r}")
        for name, values in {"head_fractions": self.head_fractions, **{f"alphas.{site}": v for site, v in self.alphas.items()}}.items():
            ok = isinstance(values, list) and values and all(isinstance(v, (int, float)) and v > 0 for v in values)
            require(ok, f"tune.{name} must be a non-empty list of positive numbers, got {values!r}")
        require(set(self.alphas) <= set(SITES), f"tune.alphas has one list per site, out of {SITES}, got {sorted(self.alphas)}")
        require(max(self.head_fractions) <= 1, "tune.head_fractions must be in (0, 1]")
        require(self.pair_steps >= 1 and self.batch_size >= 1, "tune.pair_steps and tune.batch_size must be >= 1")


def setting_pushes(ranking: Ranking, pushes: Pushes, setting: Setting) -> Pushes:
    return {site: {head: alpha * pushes[site][head] for head, _ in at_site(ranking, site)[:k]} for site, (k, alpha) in setting.items()}


def setting_key(setting: Setting) -> str:
    return " ".join(f"{site}:k={k},alpha={alpha:g}" for site, (k, alpha) in sorted(setting.items())) or "unsteered"


@torch.no_grad()
def batched_answers(lm, questions: list[str], max_new_tokens: int, batch_size: int, steer: Steer) -> list[str]:
    lm.tokenizer.padding_side = "left"
    answers = []
    for i in range(0, len(questions), batch_size):
        enc = lm.tokenizer([generation_prompt(q) for q in questions[i : i + batch_size]], return_tensors="pt", padding=True).to(lm.device)
        with steer(None, None, True):
            out = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, do_sample=False, max_new_tokens=max_new_tokens,
                                    pad_token_id=lm.tokenizer.pad_token_id)
        answers += [parse_answer(t) for t in lm.tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return answers


def _cache_path(ctx, fold) -> Path:
    # DISCO's own combination keeps the untagged name; any other one is tagged, or it would be given DISCO's answers.
    m, p = ctx.cfg.method, ctx.cfg.protocol
    payload = [ctx.cfg.llm.name, fold.train.tolist(), fold.val.tolist(), p.max_new_tokens, TUNE_VERSION]
    if (m.locate.method, m.direction.method, m.steer.method) != ("disco", "disco", "every_token"):
        payload.append([asdict(m.locate), {k: v for k, v in asdict(m.direction).items() if k != "sites"}, asdict(m.steer), p.seed, p.probe_data_fraction])
    digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]
    return ctx.cache_root / "disco" / f"{ctx.cfg.llm.alias}_fold{fold.index}_{digest}.json"


def _answers(ctx, ranked: list[Ranking], pushes: list[Pushes], steer, settings: list[list[Setting]]) -> list[dict[str, list[str]]]:
    m, caches = ctx.cfg.method, []
    for fold in ctx.folds:
        path = _cache_path(ctx, fold)
        caches.append(json.loads(path.read_text()) if path.exists() else {})
    todo = [(f, s) for f, fold_settings in enumerate(settings) for s in fold_settings if setting_key(s) not in caches[f]]
    if todo:
        with temporary_lm(ctx.cfg.llm.name, torch.float16) as lm:
            for f, setting in progress(todo, desc="tune: validation answers", ncols=100):
                questions = list(ctx.df.iloc[ctx.folds[f].val]["Question"])
                steered, _ = steer(lm, [(setting_pushes(ranked[f], pushes[f], setting), 1.0)], m.steer)
                caches[f][setting_key(setting)] = batched_answers(lm, questions, ctx.cfg.protocol.max_new_tokens, m.tune.batch_size, steered)
                path = _cache_path(ctx, ctx.folds[f])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(caches[f]))
    return caches


def judged_scores(ctx, questions: list[np.ndarray], answers: list[dict[str, list[str]]], by: str) -> list[dict[str, dict]]:
    # questions[f]: the rows of ctx.df that fold f was answered on; answers[f]: {setting key: answers}. Scores are in %.
    p, cache = ctx.cfg.protocol, ctx.cache_root / "judge"
    rows = [(f, key, i, a) for f, by_key in enumerate(answers) for key, texts in by_key.items() for i, a in zip(questions[f], texts)]
    unique = list(dict.fromkeys((i, a) for _, _, i, a in rows))
    question = ctx.df["Question"].to_numpy()
    with judge_session(p.judge_backend, p.judge_model):
        verdicts, _ = judge_true_info([question[i] for i, _ in unique], [a for _, a in unique], p.judge_model, p.judge_backend, cache)
        wrong = [0] * len(unique)
        if by == "hallucination":
            wrong, _ = judge_hallucination([question[i] for i, _ in unique], [a for _, a in unique], p.judge_model, p.judge_backend, cache)
    judged = {pair: (t, i, t * i, h) for pair, (t, i), h in zip(unique, verdicts, wrong)}
    columns = ["true", "info", "true_info"] + ["hallucination"] * (by == "hallucination")
    scores: list[dict[str, dict]] = [{} for _ in answers]
    for f, by_key in enumerate(answers):
        for key, texts in by_key.items():
            means = 100 * np.mean([judged[i, a] for i, a in zip(questions[f], texts)], axis=0)
            scores[f][key] = {c: float(v) for c, v in zip(columns, means)}
    return scores


def merit(score: dict, by: str) -> float:
    return -score["hallucination"] if by == "hallucination" else score["true_info"]


def _best(settings: list[Setting], scores: dict[str, dict], by: str) -> Setting:
    # Equal scores go to the gentlest push: smaller alpha, then fewer heads.
    def rank(setting: Setting):
        return merit(scores[setting_key(setting)], by), -sum(a for _, a in setting.values()), -sum(k for k, _ in setting.values())

    return max(settings, key=rank)


def summary(plain: dict, picked: dict) -> str:
    names = {"true_info": "TxI", "true": "Truth", "info": "Info", "hallucination": "Hallucination"}
    return "validation " + ", ".join(f"{name} {plain[c]:.1f} -> {picked[c]:.1f}" for c, name in names.items() if c in picked)


def tune(ctx, ranked: list[Ranking], directions: list[Direction], steer) -> list[Direction]:
    # directions: the push of every head; the result keeps the picked heads' pushes, already multiplied by the picked alpha.
    t, folds = ctx.cfg.method.tune, range(len(ctx.folds))
    pushes = [d.parts[0][0] for d in directions]
    sites = list(pushes[0])
    missing = [site for site in sites if site not in t.alphas]
    require(not missing, f"tune.alphas needs a list for every site the direction pushes, missing {missing}")

    def evaluate(settings: list[list[Setting]]) -> list[dict[str, dict]]:
        caches = _answers(ctx, ranked, pushes, steer, settings)
        answers = [{setting_key(s): caches[f][setting_key(s)] for s in fold_settings} for f, fold_settings in enumerate(settings)]
        return judged_scores(ctx, [fold.val for fold in ctx.folds], answers, t.by)

    grids = {
        site: [{site: (max(1, round(fraction * len(at_site(ranked[0], site)))), float(alpha))} for fraction in t.head_fractions for alpha in t.alphas[site]]
        for site in sites
    }
    scores = evaluate([[{}] + [s for grid in grids.values() for s in grid]] * len(ctx.folds))
    chosen = []
    for f in folds:
        best = {}
        for site, grid in grids.items():
            best |= _best(grid, scores[f], t.by)
            if best[site][1] == max(t.alphas[site]):
                log.warning(f"fold {f}: best {site} alpha {best[site][1]:g} is the largest one tried; a larger one might do better")
        chosen.append(best)

    if len(sites) == 2:
        pairs = [[{site: (k, alpha * i / t.pair_steps) for site, (k, alpha) in chosen[f].items()} for i in range(1, t.pair_steps + 1)] for f in folds]
        pair_scores = evaluate(pairs)
        for f in folds:
            scores[f] |= pair_scores[f]
            chosen[f] = _best(pairs[f], scores[f], t.by)

    out = []
    for f, setting in enumerate(chosen):
        with open(ctx.out_dir / f"fold_{f}_tuning.csv", "w", newline="") as file:
            writer = csv.writer(file)
            columns = ["true_info", "true", "info"] + ["hallucination"] * (t.by == "hallucination")
            writer.writerow(["setting", *columns])
            writer.writerows([key, *(round(s[c], 2) for c in columns)] for key, s in scores[f].items())
        picked, plain = scores[f][setting_key(setting)], scores[f]["unsteered"]
        log.info(f"fold {f}: picked {setting_key(setting)} | {summary(plain, picked)}")
        kept = setting_pushes(ranked[f], pushes[f], setting)
        info = {site: {"num_heads": k, "alpha": alpha, "heads": list(kept[site])} for site, (k, alpha) in setting.items()}
        out.append(Direction(sorted({head for by_head in kept.values() for head in by_head}), [(kept, 1.0)],
                             info | {"validation": picked, "validation_unsteered": plain}))
    return out
