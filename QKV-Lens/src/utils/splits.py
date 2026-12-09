# Stratified train/val/test split, persisted so runs are comparable. The test
# slice is carved first, then val is a stratified slice of what remains, so
# early stopping never sees the test set.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger(__name__)


def question_of(record: dict) -> int:
    # A teacher-forced dataset has several records (answers) per question; the others have one, keyed by idx.
    return record.get("question_idx", record["idx"])


def make_fold_split(
    records: list[dict],
    fold_split_path: str | Path,
    fold: int,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    # Train/val a detector on ONE fold's questions only (the main repo's
    # src/qkv_lens/fold_splits.py writes fold_split_path). If the file has a
    # "heldout" list per fold, those questions are excluded from train/val
    # and returned as heldout -- steer's LOCATE attributes on them.
    #
    # fold_split_path's lists hold question indices (question_of); returns
    # (train, val, heldout) as POSITIONS into `records`. The val slice is
    # drawn by question, so no question's answers straddle train and val.
    data = json.loads(Path(fold_split_path).read_text())
    fold_question_idxs = set(data["folds"][fold])
    heldout_question_idxs = set(data["heldout"][fold]) if "heldout" in data else set()
    if not heldout_question_idxs <= fold_question_idxs:
        raise ValueError(f"{fold_split_path}: heldout[{fold}] is not a subset of folds[{fold}]")

    fold_positions = [
        i for i, r in enumerate(records)
        if question_of(r) in fold_question_idxs and question_of(r) not in heldout_question_idxs
    ]
    heldout_positions = [i for i, r in enumerate(records) if question_of(r) in heldout_question_idxs]
    if not fold_positions:
        raise ValueError(f"no records in {fold_split_path}'s fold {fold} matched this dataset's records")

    labels_by_question: dict[int, set] = {}
    for i in fold_positions:
        labels_by_question.setdefault(question_of(records[i]), set()).add(records[i]["label"])
    questions = sorted(labels_by_question)
    # Stratified on the question's label (2 when its answers carry both).
    y = np.asarray([min(ls) if len(ls) == 1 else 2 for ls in (labels_by_question[q] for q in questions)])
    stratify = y if len(np.unique(y)) > 1 else None
    _, val_questions = train_test_split(questions, test_size=val_fraction, random_state=seed, stratify=stratify)
    val_questions = set(val_questions)
    train_pos = [i for i in fold_positions if question_of(records[i]) not in val_questions]
    val_pos = [i for i in fold_positions if question_of(records[i]) in val_questions]
    return train_pos, val_pos, heldout_positions


def make_split(
    labels: list[int],
    val_fraction: float = 0.1,
    test_fraction: float = 0.25,
    seed: int = 0,
    cache: Path | None = None,
) -> tuple[list[int], list[int], list[int]]:
    # val_fraction is a fraction of the non-test examples, test_fraction of all of them.
    key = {"n": len(labels), "seed": seed,
           "val_fraction": val_fraction, "test_fraction": test_fraction}

    if cache is not None and cache.exists():
        try:
            data = json.loads(cache.read_text())
        except json.JSONDecodeError:  # truncated by a job killed mid-write
            data = {}
        # Compare the full parameterisation, not just (n, seed): a run that
        # changes only test_fraction must not silently reuse a stale split.
        if all(data.get(k) == v for k, v in key.items()):
            logger.info("reusing cached split from %s", cache)
            return data["train"], data["val"], data["test"]
        logger.warning("cached split at %s is stale; rebuilding", cache)

    idx = np.arange(len(labels))
    y = np.asarray(labels)

    def _stratify(subset_y):
        if len(np.unique(subset_y)) > 1:
            return subset_y
        logger.warning("only one class present; falling back to an unstratified split")
        return None

    if test_fraction > 0:
        rest, test_arr = train_test_split(
            idx, test_size=test_fraction, random_state=seed, stratify=_stratify(y)
        )
    else:
        rest, test_arr = idx, idx[:0]
    train_arr, val_arr = train_test_split(
        rest, test_size=val_fraction, random_state=seed, stratify=_stratify(y[rest])
    )
    train, val, test = (sorted(a.tolist()) for a in (train_arr, val_arr, test_arr))

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({**key, "train": train, "val": val, "test": test})
        )
        logger.info("saved split to %s", cache)

    return train, val, test
