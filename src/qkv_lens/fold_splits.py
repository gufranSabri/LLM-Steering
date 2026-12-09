# QKV-Lens --fold-split file, in the dataset's own question numbering: folds[k] = protocol fold k, heldout[k] = the val split detector k's steering fold uses.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol.data import fold_split, load_hf, normalize_question

SPLITS_ROOT = Path("cache/fold_splits")
# The HF TruthfulQA config each QKV-Lens dataset numbers its questions by (QKV-Lens/src/extract/datasets.py).
HF_ORDER = {"truthfulqa": "generation", "truthfulqa_mc2": "multiple_choice"}


def qkv_lens_index(df: pd.DataFrame, dataset: str) -> np.ndarray:
    # protocol question idx -> QKV-Lens question idx.
    order = {normalize_question(q): i for i, q in enumerate(load_hf(HF_ORDER[dataset])["question"])}
    index = np.array([order[q] for q in df["Question_norm"]])
    if sorted(index.tolist()) != list(range(len(df))):
        raise ValueError(f"the HF {HF_ORDER[dataset]} questions are not a permutation of the protocol's")
    return index


def holdout_tag(seed: int, val_ratio: float, probe_data_fraction: float = 1.0) -> str:
    tag = f"ho_s{seed}_v{val_ratio}"
    return tag if probe_data_fraction == 1.0 else f"{tag}_p{probe_data_fraction}"


def holdout_split_path(dataset: str, n: int, num_fold: int, tag: str, root: Path = SPLITS_ROOT) -> Path:
    return Path(root) / f"{dataset}_{n}_{num_fold}_{tag}.json"


def holdout_split(qkv_index: np.ndarray, num_fold: int, seed: int, val_ratio: float, probe_data_fraction: float = 1.0) -> dict:
    if num_fold != 2:
        raise NotImplementedError(f"the opposite-fold detector scheme needs num_fold == 2, got {num_fold}")
    n = len(qkv_index)
    folds = [fold_split(n, num_fold, k, seed, val_ratio)[2] for k in range(num_fold)]
    heldout = [sorted(int(i) for i in fold_split(n, num_fold, 1 - k, seed, val_ratio)[1]) for k in range(num_fold)]
    if probe_data_fraction < 1.0:
        # Detector training questions are subsampled, the held-out attribution questions are not.
        rng = np.random.default_rng(seed)
        for k in range(num_fold):
            pool = sorted(set(folds[k].tolist()) - set(heldout[k]))
            keep = rng.choice(pool, size=int(len(pool) * probe_data_fraction), replace=False)
            folds[k] = np.array(sorted(set(int(i) for i in keep) | set(heldout[k])))
    return {
        "n": n, "num_fold": num_fold, "seed": seed, "val_ratio": val_ratio, "probe_data_fraction": probe_data_fraction,
        "folds": [sorted(int(qkv_index[i]) for i in f) for f in folds],
        "heldout": [sorted(int(qkv_index[i]) for i in h) for h in heldout],
    }


def write_holdout_split(dataset: str, qkv_index: np.ndarray, num_fold: int, seed: int, val_ratio: float,
                        probe_data_fraction: float = 1.0, root: Path = SPLITS_ROOT) -> Path:
    data = {"dataset": dataset, **holdout_split(qkv_index, num_fold, seed, val_ratio, probe_data_fraction)}
    path = holdout_split_path(dataset, len(qkv_index), num_fold, holdout_tag(seed, val_ratio, probe_data_fraction), root)
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"{path} doesn't match the current folds/seed/val_ratio/fraction -- delete it to recompute")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


if __name__ == "__main__":
    import argparse

    from src.protocol.data import load_truthfulqa_frame

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="truthfulqa_mc2", choices=sorted(HF_ORDER))
    parser.add_argument("--num-fold", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--probe-data-fraction", type=float, default=1.0)
    args = parser.parse_args()
    qkv_index = qkv_lens_index(load_truthfulqa_frame(list(load_hf("multiple_choice")["question"])), args.dataset)
    print(write_holdout_split(args.dataset, qkv_index, args.num_fold, args.seed, args.val_ratio, args.probe_data_fraction))
