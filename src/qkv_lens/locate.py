# LOCATE: direct drop-in replacement for ITI's probe-accuracy ranking.
# Instead of training a logistic probe per (layer, head) on mc2 activations,
# this loads a QKV-Lens detector trained on the OPPOSITE fold (never saw
# this fold's questions), runs Integrated Gradients attribution over a
# sample of THIS fold's own test questions (the ones about to be steered),
# aggregates into one score per (layer, segment), and takes the top-K
# exactly as ITI does (np.argsort on the score array). See
# docs/qkv_lens_for_locate.md.
#
# Fold-aware by construction (num_fold must be 2, enforced below): fold i's
# STEER uses detector_{1-i}, attribution computed over fold i's own test
# question indices -- this is the fix for the test-set leakage a single,
# mostly-trained-on detector would otherwise cause (detector trained on
# ~75% of ALL questions, steering/eval also running over all 817 across
# both folds -- most test questions would have been in the detector's own
# training set). See src/qkv_lens/fold_splits.py and
# src/qkv_lens/detector_utils.py's ensure_detector_trained.
#
# The detector is trained with extract.source="q" (Q-only), at
# n_segments == num_heads for every model this repo targets -- a segment
# *is* one query head, exactly, so per_query_head_scores below is always
# the identity (no GQA broadcasting needed; see QKV-Lens/src/config.py's
# CANONICAL_N_SEGMENTS_Q). Kept general rather than hardcoded to the
# identity case so a source="qkv" detector (narrower KV-head segments
# under GQA) would still work if ever used instead.
#
# make_locate(...) returns locate(llm) -> list[Site], the exact signature
# SteeringLLM.run_fold() calls -- every method's locate.py exports a
# locate() of this same shape, only built differently.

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


def head_sites(layer: int, head: int, head_dim: int, steer_site: str) -> list[Site]:
    # steer_site picks where the push lands for this head: "o_proj" (the
    # original ITI-style site, downstream of the head -- dead at the last
    # layer, see docs/qkv_lens_for_direction.md Sec 2.3), "q_proj" (the
    # detector's own read coordinate, pre-RoPE output of q_proj -- see
    # src/_vendor/qkv_hooks.py's "detector-read and steerer-write
    # coordinates match" comment), or "both" (push both sites per head).
    start, stop = head * head_dim, (head + 1) * head_dim
    sites = []
    if steer_site in ("o_proj", "both"):
        sites.append(Site(layer=layer, module="o_proj", hook_point="input", start=start, stop=stop))
    if steer_site in ("q_proj", "both"):
        sites.append(Site(layer=layer, module="q_proj", hook_point="output", start=start, stop=stop))
    return sites


def mean_attribution_scores(
    model_alias: str, dataset_name: str, detector_fold_i: int, question_idxs: list[int],
    n_examples: int, seed: int,
) -> tuple[np.ndarray, int]:
    # Returns (scores, n_segments): scores is (n_layers, n_segments), the
    # mean |IG attribution| over up to n_examples held-out examples drawn
    # from question_idxs (the fold being STEERED), scored by the detector
    # trained on fold detector_fold_i (the OTHER fold -- never saw
    # question_idxs). Zero leakage: the detector never trained on these
    # questions regardless of which questions are sampled from.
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

    acc = None
    for images, mask, _label in progress(examples, desc="qkv_lens attribution", ncols=100):
        attr = attribution_field(detector, images, mask)  # (L, M)
        acc = attr.numpy() if acc is None else acc + attr.numpy()
    return acc / len(examples), detector.n_segments


def per_query_head_scores(segment_scores: np.ndarray, n_segments: int, num_query_heads: int) -> np.ndarray:
    # segment_scores: (n_layers, n_segments) -> (n_layers, num_query_heads).
    # If n_segments == num_query_heads, this is the identity (no GQA
    # mismatch). Otherwise n_segments is num_kv_heads and each segment's
    # score is broadcast to the num_query_heads // n_segments query heads
    # sharing that KV group.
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
    attribution_n_examples: int, seed: int, num_heads: int,
) -> str:
    # Hashes every parameter that should determine LOCATE's head selection
    # (NOT steer_site -- which heads get picked is independent of where the
    # push lands, so the same cache entry is correctly reused across
    # steer_site values). IG's own computation is deterministic given fixed
    # inputs (see attribution_field's zero baseline, fixed linspace,
    # cudnn.deterministic forced off), but GPU-kernel floating-point
    # nondeterminism across runs was observed to flip ~27% of a close top-K
    # cutoff anyway -- see docs/qkv_lens_improvement_plan.md's Step 2 notes.
    payload = json.dumps(
        {
            "model_alias": model_alias, "dataset_name": dataset_name, "detector_fold_i": detector_fold_i,
            "question_idxs": sorted(question_idxs), "attribution_n_examples": attribution_n_examples,
            "seed": seed, "num_heads": num_heads,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def make_locate(cfg, qkv_lens_cfg, fold_i: int, test_idxs, n_questions: int, cache_dir: Path | None = None):
    # Binds THIS fold's data: attribution is computed fresh per fold using
    # the OPPOSITE fold's detector and this fold's own test question
    # indices, then cached to disk (cache_dir) keyed on every parameter
    # that determines it -- see _head_selection_cache_key -- so a later run
    # with identical parameters reuses the exact head list instead of
    # risking a different one from attribution's own run-to-run noise.
    # cache_dir=None skips the disk cache (falls back to this process's own
    # in-memory cache only). Returns locate(llm) -> list[Site].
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
                )
                head_scores = per_query_head_scores(segment_scores, n_segments, geom.n_heads)  # (L, H)
                if head_scores.shape != (geom.n_layers, geom.n_heads):
                    raise ValueError(
                        f"attribution map shape {head_scores.shape} doesn't match "
                        f"model geometry (n_layers={geom.n_layers}, n_heads={geom.n_heads})"
                    )
                flat_scores = head_scores.reshape(-1)
                top_idx = np.argsort(flat_scores)[::-1][: qkv_lens_cfg.num_heads]
                top_heads = [flattened_idx_to_layer_head(int(i), geom.n_heads) for i in top_idx]
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(top_heads))
            cache["top_heads"] = top_heads

        top_heads = cache["top_heads"]
        top_heads_holder[:] = top_heads
        return [
            site for layer, head in top_heads
            for site in head_sites(layer, head, geom.head_dim, qkv_lens_cfg.steer_site)
        ]

    locate.top_heads = top_heads_holder  # readable by the caller after locate(llm) runs, for logging
    return locate
