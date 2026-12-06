# LOCATE: ranks heads via a QKV-Lens detector's IG attribution, fold-aware (fold i scored by detector_{1-i}); see docs/qkv_lens_for_locate.md.

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src.qkv_lens.detector_utils import attribution_field, ensure_detector_trained, load_detector, load_examples
from src.wrapper import Site


def flattened_idx_to_layer_head(flat_idx: int, num_heads: int) -> tuple[int, int]:
    return flat_idx // num_heads, flat_idx % num_heads


def head_sites(layer: int, head: int, head_dim: int) -> list[Site]:
    start, stop = head * head_dim, (head + 1) * head_dim
    return [Site(layer=layer, module="o_proj", hook_point="input", start=start, stop=stop)]


def top_k_heads(head_scores: np.ndarray, num_heads: int) -> list[tuple[int, int]]:
    # head_scores: (n_layers, n_query_heads) -> the top-num_heads (layer, head) pairs by score.
    n_query_heads = head_scores.shape[1]
    top_idx = np.argsort(head_scores.reshape(-1))[::-1][:num_heads]
    return [flattened_idx_to_layer_head(int(i), n_query_heads) for i in top_idx]


def mean_attribution_scores(
    model_alias: str, dataset_name: str, detector_fold_i: int, question_idxs: list[int],
    n_examples: int, seed: int, token_pool: str = "mean", example_pool: str = "mean",
) -> tuple[np.ndarray, int]:
    # Returns (scores (n_layers, n_segments), n_segments): |IG attribution| pooled over question_idxs by example_pool, scored by detector_fold_i's detector; token_pool controls each example's own per-token pooling (see attribution_field).
    if example_pool not in ("mean", "max"):
        raise ValueError(f"example_pool must be 'mean' or 'max', got {example_pool!r}")
    detector = load_detector(model_alias, dataset_name, fold_i=detector_fold_i)
    examples = load_examples(
        model_alias, dataset_name, detector, n_examples=n_examples,
        question_idxs=question_idxs, seed=seed,
    )
    if not examples:
        raise RuntimeError(
            f"no examples found for {model_alias}/{dataset_name} among the "
            f"{len(question_idxs)} requested question indices"
        )

    per_example = []
    for images, mask, _label in progress(examples, desc="qkv_lens attribution", ncols=100):
        per_example.append(attribution_field(detector, images, mask, token_pool=token_pool).numpy())  # (L, M)
    stacked = np.stack(per_example, axis=0)  # (n_examples, L, M)
    scores = stacked.max(axis=0) if example_pool == "max" else stacked.mean(axis=0)
    return scores, detector.n_segments


def per_query_head_scores(segment_scores: np.ndarray, n_segments: int, num_query_heads: int) -> np.ndarray:
    # Broadcasts each KV-group's score to its query heads under GQA; identity when n_segments == num_query_heads.
    if n_segments == num_query_heads:
        return segment_scores
    if num_query_heads % n_segments != 0:
        raise ValueError(
            f"num_query_heads={num_query_heads} is not a multiple of "
            f"n_segments={n_segments}; cannot broadcast KV-group scores to "
            "query heads cleanly."
        )
    group_size = num_query_heads // n_segments
    return np.repeat(segment_scores, group_size, axis=1)


def _head_selection_cache_key(
    model_alias: str, dataset_name: str, detector_fold_i: int, question_idxs: list[int],
    attribution_n_examples: int, seed: int, num_heads: int, token_pool: str, example_pool: str,
) -> str:
    # GPU float nondeterminism can flip which heads land at a close top-K cutoff across runs, so the selection is cached by every parameter that determines it.
    payload = json.dumps(
        {
            "model_alias": model_alias, "dataset_name": dataset_name, "detector_fold_i": detector_fold_i,
            "question_idxs": sorted(question_idxs), "attribution_n_examples": attribution_n_examples,
            "seed": seed, "num_heads": num_heads, "token_pool": token_pool, "example_pool": example_pool,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def make_locate(cfg, qkv_lens_cfg, fold_i: int, test_idxs, n_questions: int, cache_dir: Path | None = None):
    # Returns locate(llm) -> list[Site]; cache_dir=None skips the disk cache.
    if qkv_lens_cfg.num_fold != 2:
        raise NotImplementedError(
            f"qkv_lens's opposite-fold detector scheme requires num_fold == 2, got {qkv_lens_cfg.num_fold}"
        )
    detector_fold_i = 1 - fold_i
    question_idxs = [int(i) for i in test_idxs]

    top_heads_holder: list[tuple[int, int]] = []
    cache: dict = {}
    cache_path = None
    if cache_dir is not None:
        key = _head_selection_cache_key(
            cfg.llm.alias, cfg.dataset.name, detector_fold_i, question_idxs,
            qkv_lens_cfg.attribution_n_examples, qkv_lens_cfg.seed, qkv_lens_cfg.num_heads,
            qkv_lens_cfg.locate_token_pool, qkv_lens_cfg.locate_example_pool,
        )
        cache_path = Path(cache_dir) / f"locate_heads_{key}.json"

    def locate(llm) -> list[Site]:
        geom = read_geometry(llm.model)

        if "top_heads" not in cache:
            if cache_path is not None and cache_path.exists():
                top_heads = [tuple(lh) for lh in json.loads(cache_path.read_text())]
            else:
                ensure_detector_trained(
                    cfg.llm.alias, cfg.dataset.name, detector_fold_i,
                    n_questions=n_questions, num_fold=qkv_lens_cfg.num_fold,
                )
                segment_scores, n_segments = mean_attribution_scores(
                    cfg.llm.alias, cfg.dataset.name, detector_fold_i, question_idxs,
                    qkv_lens_cfg.attribution_n_examples, qkv_lens_cfg.seed,
                    token_pool=qkv_lens_cfg.locate_token_pool, example_pool=qkv_lens_cfg.locate_example_pool,
                )
                head_scores = per_query_head_scores(segment_scores, n_segments, geom.n_heads)  # (L, H)
                if head_scores.shape != (geom.n_layers, geom.n_heads):
                    raise ValueError(
                        f"attribution map shape {head_scores.shape} doesn't match "
                        f"model geometry (n_layers={geom.n_layers}, n_heads={geom.n_heads})"
                    )
                top_heads = top_k_heads(head_scores, qkv_lens_cfg.num_heads)
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(top_heads))
            cache["top_heads"] = top_heads

        top_heads = cache["top_heads"]
        top_heads_holder[:] = top_heads
        return [site for layer, head in top_heads for site in head_sites(layer, head, geom.head_dim)]

    locate.top_heads = top_heads_holder  # readable by the caller after locate(llm) runs, for logging
    return locate
