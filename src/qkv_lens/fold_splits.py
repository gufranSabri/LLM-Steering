# Canonical 2-fold question-index partition for TruthfulQA, shared by BOTH
# the qkv_lens steering experiment (run.py) and the QKV-Lens detector
# training (QKV-Lens/detector.py train --fold-split, which reads this same
# JSON file directly -- it does NOT import this module, since QKV-Lens/ is a
# separate standalone codebase; see that script's own fold-split loader).
#
# A detector trained on fold i's questions must only ever be used to steer
# fold (1-i)'s questions -- computing this split independently in two places
# risked the two codebases drifting (e.g. a different seed, a shuffle one
# side has and the other doesn't). Saving it once to disk and having both
# sides read the same file removes that risk entirely.
#
# fold_idxs[i] is fold i's TEST question set -- same np.array_split
# convention src/iti/run.py's own (independently computed, but this makes it
# exact) fold_idxs uses. Deterministic given (n, num_fold); no seed needed.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLITS_ROOT = Path("cache/fold_splits")


def split_path(dataset: str, n: int, num_fold: int) -> Path:
    return SPLITS_ROOT / f"{dataset}_{n}_{num_fold}.json"


def compute_folds(n: int, num_fold: int) -> list[list[int]]:
    return [fold.tolist() for fold in np.array_split(np.arange(n), num_fold)]


def load_or_compute_folds(dataset: str, n: int, num_fold: int) -> list[list[int]]:
    path = split_path(dataset, n, num_fold)
    if path.exists():
        data = json.loads(path.read_text())
        if data["n"] == n and data["num_fold"] == num_fold:
            return data["folds"]
        raise ValueError(
            f"{path} exists but doesn't match n={n}, num_fold={num_fold} "
            f"(found n={data['n']}, num_fold={data['num_fold']}) -- delete it to recompute"
        )
    folds = compute_folds(n, num_fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": dataset, "n": n, "num_fold": num_fold, "folds": folds}, indent=2))
    return folds
