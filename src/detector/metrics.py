from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(labels, scores) -> float:
    labels = np.asarray(labels)
    return float(roc_auc_score(labels, scores)) if len(set(labels.tolist())) == 2 else float("nan")


def mean_auroc_ci(folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]], reps: int, seed: int = 0) -> tuple[float, float]:
    # folds: (question rows, labels, scores) per fold. Resamples questions within each fold, with all of a question's answers, and takes
    # the 2.5th and 97.5th percentiles of the mean per-fold AUROC.
    rng = np.random.default_rng(seed)
    groups = []
    for rows, labels, scores in folds:
        index = {}
        for n, r in enumerate(rows.tolist()):
            index.setdefault(r, []).append(n)
        groups.append(([np.array(v) for v in index.values()], labels, scores))
    draws = []
    for _ in range(reps):
        values = []
        for members, labels, scores in groups:
            pick = np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))])
            values.append(auroc(labels[pick], scores[pick]))
        if np.all(np.isfinite(values)):
            draws.append(np.mean(values))
    if not draws:
        return float("nan"), float("nan")
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
