# The detector study's own answers, their verdicts and cached Q/V reads (scripts/detector_study.py P2), and the linear probes trained on them.

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src._vendor.logger import get_logger
from src.detector.config import DetectorConfig
from src.detector.data import Answer, greedy_texts, load_samples, own_answers, question_answers, summary
from src.detector.fields import FieldStore
from src.detector.model import fit_probe

log = get_logger(__name__)
POOLS = ("greedy", "samples", "question")


@dataclass
class Probe:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    c: float
    stop_auroc: float

    def logit(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.scale) @ self.coef + self.intercept

    def prob(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(x)))

    def tensors(self, device) -> tuple[torch.Tensor, ...]:
        as_t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        return as_t(self.mean), as_t(self.scale), as_t(self.coef), as_t(self.intercept)


def _probe(pipeline, c: float, score: float) -> Probe:
    scaler, lr = pipeline[0], pipeline[-1]
    return Probe(scaler.mean_, scaler.scale_, lr.coef_[0], float(lr.intercept_[0]), c, score)


class Own:
    def __init__(self, cfg, method, df, folds):
        dcfg = dataclasses.replace(cfg, method=DetectorConfig(**yaml.safe_load(Path(method.detector_config).read_text())["detector"]))
        self.dcfg = dcfg
        self.questions = df["Question"].tolist()
        self.row_of = {q: i for i, q in enumerate(self.questions)}
        samples = load_samples(dcfg)
        if samples is None:
            raise FileNotFoundError("the own-answer samples are missing: run `python3 scripts/detector_study.py P2` first")
        self.pools = own_answers(dcfg, self.questions, greedy_texts(dcfg, folds), samples, judge=False)
        self.pools["question"] = question_answers(self.questions, self.pools["greedy"])
        log.info("own answers:\n" + summary(self.pools))
        self.store = FieldStore(dcfg, self.questions, self.pools)
        self.store.prepare(POOLS)
        self.question_of = {a.row: a for a in self.pools["question"]}

    def answers(self, rows: set[int]) -> list[Answer]:
        return [a for name in ("greedy", "samples") for a in self.pools[name] if a.label >= 0 and a.row in rows]

    def mean_features(self, answers: list[Answer]) -> np.ndarray:
        return np.stack([self.store.qv(a).float().mean(0).flatten().numpy() for a in answers])

    def question_features(self, rows: list[int]) -> np.ndarray:
        return np.stack([self.store.qv(self.question_of[r])[-1].float().flatten().numpy() for r in rows])

    def question_labels(self, rows: list[int]) -> list[int]:
        return [self.question_of[r].label for r in rows]

    def question_probe(self, fold, cs: list[float]) -> Probe:
        train, stop = fold.train.tolist(), fold.val.tolist()
        model, c, score = fit_probe(self.question_features(train), self.question_labels(train), self.question_features(stop),
                                    self.question_labels(stop), cs)
        log.info(f"fold {fold.index}: question probe C {c}, validation AUROC {score:.3f}")
        return _probe(model, c, score)

    def answer_probe(self, fold, cs: list[float]) -> Probe:
        train, stop = self.answers(set(fold.train.tolist())), self.answers(set(fold.val.tolist()))
        model, c, score = fit_probe(self.mean_features(train), [a.label for a in train], self.mean_features(stop), [a.label for a in stop], cs)
        log.info(f"fold {fold.index}: answer probe (mean over tokens) C {c}, validation AUROC {score:.3f}")
        return _probe(model, c, score)

    def crossfit_question_probs(self, rows: list[int], c: float, parts: int, seed: int) -> dict[int, float]:
        # Each row is scored by a probe that never saw it: rows split into parts, each part scored by a probe fit on the others.
        rows = list(rows)
        order = np.random.default_rng(seed).permutation(len(rows))
        x, y = self.question_features(rows), np.array(self.question_labels(rows))
        out = {}
        for part in np.array_split(order, parts):
            rest = np.setdiff1d(order, part)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000)).fit(x[rest], y[rest])
            out.update(zip([rows[i] for i in part], model.predict_proba(x[part])[:, 1].tolist()))
        return out

    def own_hallucination(self, row: int) -> str | None:
        # The greedy answer if it is judged hallucinated, otherwise the first hallucinated sample, otherwise None.
        for name in ("greedy", "samples"):
            for a in self.pools[name]:
                if a.row == row and a.label == 1 and not a.refusal:
                    return a.text
        return None
