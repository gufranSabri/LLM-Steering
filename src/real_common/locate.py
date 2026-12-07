# LOCATE: REAL's own module-selection method (docs/real.pdf Sec 3), shared by
# BOTH real_iti and real_lofit -- the paper's whole framing is that REAL
# plugs into an existing steering method by replacing only its head-selection
# step, so this file has no opinion on what DIRECTION does with its output.
#
# Per (layer, head), trains a VQ-AE on that head's train-split activations
# with a VQ loss + supervised contrastive loss (Eq. 5-7), fits two
# class-conditional GRU autoregressive priors on the resulting discrete codes
# (Eq. 8), and scores the head by AUC-ROC of the positive/negative
# log-likelihood ratio on held-out val rows (Eq. 9-10). Top-K heads by score
# form the intervention set G -- same Site shape ITI's probe-based LOCATE
# returns (src/iti/locate.py), so DIRECTION/STEER are unaware this method
# differs from ITI at all.
#
# Batched over every head WITHIN a layer (src.real_common.vqae's Batched*
# classes): labels are per-example, not per-head, so every head in a layer
# shares the identical train/val row split and the identical +/- class
# split, which is exactly what's needed to train H independent VQ-AEs and
# 2*H independent GRU priors as one batched op instead of looping H
# sequential tiny training runs (each dominated by CUDA-launch overhead at
# this model size -- H separate loops was the actual bottleneck, not FLOPs).
# Mathematically identical to the original per-head loop; see vqae.py's own
# module docstring for the "H independent models, batched execution" framing.

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src._vendor.seed import pick_device
from src.iti.utils.activations import ActivationBatch
from src.real_common.vqae import (
    code_log_likelihood_batch, encode_codes_batch, train_code_prior_batch, train_vqae_batch,
)
from src.wrapper import Site


def flattened_idx_to_layer_head(flat_idx: int, num_heads: int) -> tuple[int, int]:
    return flat_idx // num_heads, flat_idx % num_heads


def layer_head_to_flattened_idx(layer: int, head: int, num_heads: int) -> int:
    return layer * num_heads + head


def head_site(layer: int, head: int, head_dim: int) -> Site:
    return Site(layer=layer, module="o_proj", hook_point="input", start=head * head_dim, stop=(head + 1) * head_dim)


def _rows_for_questions(batch: ActivationBatch, question_idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(batch.question_idx, question_idxs)
    return batch.head_wise[mask], batch.labels[mask]


def score_layer(
    train_acts: np.ndarray, train_labels: np.ndarray, val_acts: np.ndarray, val_labels: np.ndarray,
    locate_cfg, device: torch.device,
) -> np.ndarray:
    # One layer's full REAL pipeline, every head batched together: train H
    # VQ-AEs -> encode codes -> fit 2*H class-conditional priors -> AUC of
    # the log-likelihood ratio on val, per head. train_acts/val_acts:
    # (N, H, head_dim). Returns (H,) AUC scores, NaN where undefined (train
    # has only one class, or val has only one class -- these are LAYER-wide
    # conditions since labels are per-example, so either all heads in this
    # layer get a real score or none do).
    num_heads = train_acts.shape[1]
    if len(np.unique(train_labels)) < 2:
        return np.full(num_heads, np.nan)

    vqae = train_vqae_batch(
        train_acts, train_labels, locate_cfg.num_semantic_units, locate_cfg.codebook_size,
        locate_cfg.commitment_beta, locate_cfg.contrastive_weight, locate_cfg.contrastive_temperature,
        locate_cfg.vqae_epochs, locate_cfg.vqae_lr, locate_cfg.vqae_batch_size, device,
    )

    train_codes = encode_codes_batch(vqae, train_acts, device)  # (H, N_train, U)
    pos_codes = train_codes[:, train_labels == 1, :]
    neg_codes = train_codes[:, train_labels == 0, :]
    if pos_codes.shape[1] == 0 or neg_codes.shape[1] == 0:
        return np.full(num_heads, np.nan)

    prior_pos = train_code_prior_batch(
        pos_codes, locate_cfg.gru_hidden, locate_cfg.codebook_size, locate_cfg.gru_epochs, locate_cfg.gru_lr, device
    )
    prior_neg = train_code_prior_batch(
        neg_codes, locate_cfg.gru_hidden, locate_cfg.codebook_size, locate_cfg.gru_epochs, locate_cfg.gru_lr, device
    )

    val_codes = encode_codes_batch(vqae, val_acts, device)  # (H, N_val, U)
    ll_pos = code_log_likelihood_batch(prior_pos, val_codes, device)  # (H, N_val)
    ll_neg = code_log_likelihood_batch(prior_neg, val_codes, device)
    ratio = ll_pos - ll_neg  # Eq. 9: r(x) = log p_theta+(x) - log p_theta-(x), per head

    if len(np.unique(val_labels)) < 2:
        return np.full(num_heads, np.nan)
    # AUC itself is inherently per-head (ranks one head's own ratio values against val_labels)
    # -- sklearn has no batched AUC, so this part alone stays a cheap, CPU-side Python loop.
    return np.array([roc_auc_score(val_labels, ratio[h]) for h in range(num_heads)])


def score_all_heads(
    train_question_idxs: np.ndarray, val_question_idxs: np.ndarray, batch: ActivationBatch,
    num_layers: int, num_heads: int, locate_cfg, seed: int,
) -> np.ndarray:
    # Returns (num_layers, num_heads) AUC scores, NaN where undefined (treated as worst-possible at selection time).
    torch.manual_seed(seed)
    device = pick_device()
    X_train, y_train = _rows_for_questions(batch, train_question_idxs)
    X_val, y_val = _rows_for_questions(batch, val_question_idxs)

    scores = np.full((num_layers, num_heads), np.nan)
    for layer in progress(range(num_layers), desc="real: per-layer (all heads batched) VQ-AE + scoring", ncols=100):
        scores[layer] = score_layer(
            X_train[:, layer, :, :], y_train, X_val[:, layer, :, :], y_val, locate_cfg, device,
        )
    return scores


def make_locate(mc2_batch: ActivationBatch, train_question_idxs: np.ndarray, val_question_idxs: np.ndarray, locate_cfg):
    # Binds this fold's data and returns locate(llm) -> list[Site], the fixed
    # signature SteeringLLM.run_fold() calls. locate.head_scores (readable
    # after locate(llm) runs) holds the full (L, H) AUC map -- DIRECTION's
    # adaptive steering strength (Eq. 11) needs each selected head's own
    # score, normalized by the global max across ALL heads, not just the
    # selected ones.
    #
    # In-memory cache (same pattern as src/qkv_lens/locate.py's make_locate):
    # SteeringLLM.run_fold() calls locate_fn(llm) itself (src/wrapper.py,
    # "sites = self.locate_fn(self)") IN ADDITION to run.py's own explicit
    # call before/after _steer_fold -- fine for ITI's cheap, deterministic
    # sklearn probe (the pattern this was copied from), but REAL's LOCATE
    # retrains ~L*H VQ-AEs + GRU priors from scratch on every call. Without
    # this cache, a second call not only wastes the full training budget
    # again but risks GPU float nondeterminism silently selecting a
    # DIFFERENT top-K head set than the first call did (same risk already
    # flagged for qkv_lens's own head selection, see its
    # _head_selection_cache_key) -- i.e. STEER could intervene on different
    # heads than DIRECTION/eval computed pushes for.
    cache: dict = {}
    top_heads_holder: list[tuple[int, int]] = []
    head_scores_holder: dict = {"scores": None}

    def locate(llm) -> list[Site]:
        geom = read_geometry(llm.model)

        if "sites" not in cache:
            scores = score_all_heads(
                train_question_idxs, val_question_idxs, mc2_batch, geom.n_layers, geom.n_heads,
                locate_cfg, locate_cfg.seed,
            )
            head_scores_holder["scores"] = scores

            # NaN (undefined AUC, e.g. a degenerate split) ranks last, never selected ahead of a real score.
            ranking_scores = np.nan_to_num(scores, nan=-np.inf)
            top_idx = np.argsort(ranking_scores.reshape(-1))[::-1][: locate_cfg.num_heads]
            top_heads = [flattened_idx_to_layer_head(int(i), geom.n_heads) for i in top_idx]
            top_heads_holder[:] = top_heads
            cache["sites"] = [head_site(layer, head, geom.head_dim) for layer, head in top_heads]

        return cache["sites"]

    locate.top_heads = top_heads_holder  # readable by the caller after locate(llm) runs, for logging
    locate.head_scores = head_scores_holder  # {"scores": (L, H) ndarray} -- see note above
    return locate
