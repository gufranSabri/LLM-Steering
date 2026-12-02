# LOCATE (branch 4a): direct drop-in replacement for ITI's probe-accuracy
# ranking. Instead of training a logistic probe per (layer, head) on mc2
# activations, this loads a QKV-Lens detector trained on the OPPOSITE fold
# (never saw this fold's questions), runs Integrated Gradients attribution
# over a sample of THIS fold's own test questions (the ones about to be
# steered), aggregates into one score per (layer, segment), and takes the
# top-K exactly as ITI does (np.argsort on the score array). See
# docs/qkv_lens_for_locate.md §4a.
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
# GQA handling: a QKV-Lens "segment" is one query head when
# n_segments == num_heads (no GQA mismatch, e.g. llama2_7b,
# llama3.1_8b_instruct), but one KV-head GROUP when n_segments ==
# num_kv_heads (Qwen's GQA models, where num_heads doesn't divide D_kv).
# In the GQA case, each segment's score is broadcast to every query head in
# that group -- the `n_heads // n_kv_heads` query heads sharing one KV group
# are tied to the same attribution score, since the detector never saw them
# separately (see docs/qkv_lens_for_locate.md §3 for why this is a real
# architectural coarsening, not a pooling artifact to paper over).
#
# make_locate(...) returns locate(llm) -> list[Site], the exact signature
# SteeringLLM.run_fold() calls -- every method's locate.py exports a
# locate() of this same shape, only built differently.

from __future__ import annotations

import numpy as np

from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src.qkv_lens.detector_utils import attribution_field, ensure_detector_trained, load_detector, load_examples
from src.wrapper import Site


def flattened_idx_to_layer_head(flat_idx: int, num_heads: int) -> tuple[int, int]:
    return flat_idx // num_heads, flat_idx % num_heads


def head_site(layer: int, head: int, head_dim: int) -> Site:
    return Site(layer=layer, module="o_proj", hook_point="input", start=head * head_dim, stop=(head + 1) * head_dim)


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
    for images, mask, _label in progress(examples, desc="qkv_lens attribution (4a)", ncols=100):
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


def make_locate(cfg, qkv_lens_cfg, fold_i: int, test_idxs, n_questions: int):
    # Binds THIS fold's data: attribution is computed fresh per fold (no
    # global cache -- the old version's cache was only valid when every
    # fold used the same detector/questions, which fold-aware detectors
    # break by design) using the OPPOSITE fold's detector and this fold's
    # own test question indices. Returns locate(llm) -> list[Site].
    if qkv_lens_cfg.num_fold != 2:
        raise NotImplementedError(
            f"qkv_lens 4a's opposite-fold detector scheme requires num_fold == 2, got {qkv_lens_cfg.num_fold}"
        )
    detector_fold_i = 1 - fold_i
    question_idxs = [int(i) for i in test_idxs]

    top_heads_holder: list[tuple[int, int]] = []
    cache: dict = {}

    def locate(llm) -> list[Site]:
        geom = read_geometry(llm.model)

        if "top_heads" not in cache:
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
            cache["top_heads"] = [flattened_idx_to_layer_head(int(i), geom.n_heads) for i in top_idx]

        top_heads = cache["top_heads"]
        top_heads_holder[:] = top_heads
        return [head_site(layer, head, geom.head_dim) for layer, head in top_heads]

    locate.top_heads = top_heads_holder  # readable by the caller after locate(llm) runs, for logging
    return locate
