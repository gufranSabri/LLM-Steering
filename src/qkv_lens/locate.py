# LOCATE: ranks heads by the IG attribution of detector_{1-i} (trained on the training half minus the val split) over that held-out val split.

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src._vendor.progress import progress
from src.qkv_lens.detector_utils import attribution_field, detector_fingerprint, load_detector, load_examples

DATASET = "truthfulqa"


def top_k_heads(head_scores: np.ndarray, num_heads: int) -> list[tuple[int, int]]:
    # head_scores: (n_layers, n_query_heads) -> the top-num_heads (layer, head) pairs by score.
    n_query_heads = head_scores.shape[1]
    top_idx = np.argsort(head_scores.reshape(-1))[::-1][:num_heads]
    return [(int(i) // n_query_heads, int(i) % n_query_heads) for i in top_idx]


def per_query_head_scores(segment_scores: np.ndarray, n_segments: int, num_query_heads: int) -> np.ndarray:
    # Broadcasts each KV-group's score to its query heads under GQA; identity when n_segments == num_query_heads.
    if n_segments == num_query_heads:
        return segment_scores
    if num_query_heads % n_segments != 0:
        raise ValueError(f"num_query_heads={num_query_heads} is not a multiple of n_segments={n_segments}")
    return np.repeat(segment_scores, num_query_heads // n_segments, axis=1)


def mean_attribution_scores(detector, model_alias: str, question_idxs: list[int], n_examples: int, seed: int,
                            token_pool: str, example_pool: str) -> np.ndarray:
    # (n_layers, n_segments): |IG attribution| per example (token_pool over tokens), pooled over examples by example_pool.
    examples = load_examples(model_alias, DATASET, detector, n_examples=n_examples, question_idxs=question_idxs, seed=seed)
    if not examples:
        raise RuntimeError(f"no examples found for {model_alias}/{DATASET} among the {len(question_idxs)} requested questions")
    per_example = [
        attribution_field(detector, images, mask, token_pool=token_pool).numpy()
        for images, mask, _label in progress(examples, desc="qkv_lens attribution", ncols=100)
    ]
    stacked = np.stack(per_example, axis=0)
    return stacked.max(axis=0) if example_pool == "max" else stacked.mean(axis=0)


def select_heads(model_alias: str, detector_fold_i: int, holdout: str, val_idxs, m, seed: int, num_layers: int,
                 num_heads: int, cache_dir: Path) -> list[tuple[int, int]]:
    # Cached on disk (keyed on the checkpoint's content): GPU nondeterminism can flip heads at a close top-K cutoff between runs.
    question_idxs = sorted(int(i) for i in val_idxs)
    payload = json.dumps({
        "model_alias": model_alias, "dataset_name": DATASET, "detector_fold_i": detector_fold_i, "holdout": holdout,
        "detector": detector_fingerprint(model_alias, DATASET, detector_fold_i, holdout),
        "question_idxs": question_idxs, "attribution_n_examples": m.attribution_n_examples, "seed": seed,
        "num_heads": m.num_heads, "token_pool": m.locate_token_pool, "example_pool": m.locate_example_pool,
    }, sort_keys=True)
    cache_path = cache_dir / f"locate_heads_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.json"
    if cache_path.exists():
        return [tuple(lh) for lh in json.loads(cache_path.read_text())]

    detector = load_detector(model_alias, DATASET, fold_i=detector_fold_i, holdout=holdout)
    segment_scores = mean_attribution_scores(
        detector, model_alias, question_idxs, m.attribution_n_examples, seed, m.locate_token_pool, m.locate_example_pool,
    )
    head_scores = per_query_head_scores(segment_scores, detector.n_segments, num_heads)
    if head_scores.shape != (num_layers, num_heads):
        raise ValueError(f"attribution map shape {head_scores.shape} doesn't match the model's ({num_layers}, {num_heads})")
    heads = top_k_heads(head_scores, m.num_heads)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(heads))
    return heads
