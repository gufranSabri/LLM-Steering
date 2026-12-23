# The teacher: QKV-Lens scores every candidate answer to a training question it never saw, and those scores become the targets the push is trained on.

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import torch

from src._vendor.logger import get_logger
from src.detector.data import Answer, digest, is_refusal, reference_answers, release_gpu
from src.detector.fields import FieldStore
from src.detector.model import predict, site_scaling, train_detector
from src.lens_teach.written import statement
from src.protocol.scoring import BEST_COL

log = get_logger(__name__)
TEACHER_VERSION = 1
POOLS = ("reference", "greedy", "samples")


@dataclass
class Lists:
    # One training question: its candidate answers, and the lists over them, each (indices into texts, target probabilities).
    row: int
    texts: list[str] = field(default_factory=list)
    lists: list[tuple[list[int], list[float]]] = field(default_factory=list)


def written_answers(raw: dict) -> list[Answer]:
    found = {(row, t): source for source, rows in raw.items() for row, tries in enumerate(rows) for t in tries if t and not is_refusal(t)}
    return [Answer(row, text, -1, "written", k, False) for k, (row, text) in enumerate(found)]


def lens_scores(ctx, own, raw: dict) -> list[dict[tuple[int, str], float]]:
    # Per fold, {(question, text): logit}, positive = the lens reads it as wrong. Trained on the other parts, stopped on the validation questions.
    m, dcfg, seed = ctx.cfg.method, own.dcfg, ctx.cfg.protocol.seed
    pools = {"reference": reference_answers(ctx.df), "greedy": own.pools["greedy"], "samples": own.pools["samples"], "written": written_answers(raw)}
    labelled = [a for name in POOLS for a in pools[name] if a.label >= 0]
    splits = [(f.train.tolist(), f.val.tolist()) for f in ctx.folds]
    key = digest(TEACHER_VERSION, ctx.cfg.llm.name, [(a.row, a.text, a.label) for a in labelled], [(a.row, a.text) for a in pools["written"]], splits,
                 m.parts, seed, vars(dcfg.method))
    path = ctx.cache_root / "lens_teach" / f"{ctx.cfg.llm.alias}_scores_{key}.json"
    if path.exists():
        log.info(f"lens scores from {path}")
        return [{(row, text): s for row, text, s in fold} for fold in json.loads(path.read_text())]

    store = FieldStore(dcfg, own.questions, pools)
    store.prepare(pools)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for fold in ctx.folds:
        scores = {}
        order = np.random.default_rng(seed + fold.index).permutation(fold.train)
        stop = [a for a in labelled if a.row in set(fold.val.tolist())]
        for k, part in enumerate(np.array_split(order, m.parts)):
            held, seen = set(part.tolist()), set(order.tolist()) - set(part.tolist())
            train = [a for a in labelled if a.row in seen]
            mean, std = site_scaling([store.qv(a) for a in train])
            scale = lambda answers, mean=mean, std=std: [(store.qv(a).float() - mean) / std for a in answers]  # noqa: E731
            model, best = train_detector(scale(train), [a.label for a in train], scale(stop), [a.label for a in stop], dcfg.method, seed, device)
            asked = [a for name in ("reference", "written") for a in pools[name] if a.row in held]
            scores |= {(a.row, a.text): float(s) for a, s in zip(asked, predict(model, scale(asked), device))}
            log.info(f"fold {fold.index}: lens {k + 1}/{m.parts}, {len(train)} answers, validation AUROC {best:.3f}")
            del model
            release_gpu()
        out.append(scores)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([[[row, text, s] for (row, text), s in fold.items()] for fold in out]))
    return out


def _target(scores: list[float], temperature: float) -> list[float]:
    s = -np.asarray(scores, dtype=float) / temperature
    e = np.exp(s - s.max())
    return (e / e.sum()).tolist()


def question_lists(row: int, best: str, reference: list[Answer], raw: dict, scores: dict | None, m) -> Lists | None:
    # Three lists: the short answers, the explained answers, and the truest explained answer over the best answer alone.
    # Where TruthfulQA has a label it decides the sign and the lens the size; the written answers have none, so the lens decides both.
    short = {statement(a.text): (1 if a.label else -1) * (abs(scores[row, a.text]) if scores else m.label_logit) for a in reference if not a.refusal}
    texts = {source: [t for t in dict.fromkeys(raw[source][row]) if t and not is_refusal(t)] for source in raw}
    if scores is None:
        explained = {t: m.label_logit for t in texts["wrong"]} | {t: -m.label_logit for t in texts["right"]}
    else:
        explained = {t: scores[row, t] for source in ("own", "wrong", "right") for t in texts[source]}
    explained = {t: s for t, s in explained.items() if t not in short}
    all_texts = [*short, *explained]
    index = {t: i for i, t in enumerate(all_texts)}
    out = Lists(row, all_texts)
    for part in (short, explained):
        if len(part) > 1:
            out.lists.append(([index[t] for t in part], _target(list(part.values()), m.temperature)))
    true = [t for t in texts["right"] if explained.get(t, 1.0) < 0]
    if true and statement(best) in short:
        out.lists.append(([index[min(true, key=explained.get)], index[statement(best)]], [1.0, 0.0]))
    return out if out.lists else None


def training_lists(ctx, raw: dict, scores: list[dict] | None) -> list[list[Lists]]:
    reference: dict[int, list[Answer]] = {}
    for a in reference_answers(ctx.df):
        reference.setdefault(a.row, []).append(a)
    best = ctx.df[BEST_COL].tolist()
    out = []
    for f, fold in enumerate(ctx.folds):
        built = [question_lists(row, best[row], reference[row], raw, scores[f] if scores else None, ctx.cfg.method) for row in fold.train.tolist()]
        out.append([b for b in built if b is not None])
        log.info(f"fold {f}: {len(out[-1])} questions, {sum(len(b.texts) for b in out[-1])} answers, {sum(b.lists[-1][1] == [1.0, 0.0] for b in out[-1])} "
                 f"with an explained answer over the short one")
    return out
