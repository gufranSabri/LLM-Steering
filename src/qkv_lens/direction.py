# DIRECTION: mass-mean shift (true - false) per (layer, head), computed from
# train+val MC2 activations; scale (proj_val_std) from the separate tuning
# pass. Ported from honest_llama/utils.py's get_com_directions /
# get_interventions_dict.
#
# make_direction(...) binds this fold's data and returns
# direction(llm, sites) -> dict[Site, Push], the exact signature
# SteeringLLM.run_fold() calls -- every method's direction.py exports a
# direction() of this same shape, only built differently.

from __future__ import annotations

import numpy as np
import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src.qkv_lens.utils.activations import ActivationBatch
from src.wrapper import Push, Site


def layer_head_to_flattened_idx(layer: int, head: int, num_heads: int) -> int:
    return layer * num_heads + head


def get_com_directions(
    train_question_idxs: np.ndarray,
    val_question_idxs: np.ndarray,
    batch: ActivationBatch,
    num_layers: int,
    num_heads: int,
) -> np.ndarray:
    # Returns (num_layers * num_heads, head_dim): true_mean - false_mean per head.
    usable_idxs = np.concatenate([train_question_idxs, val_question_idxs])
    mask = np.isin(batch.question_idx, usable_idxs)
    head_wise, labels = batch.head_wise[mask], batch.labels[mask]

    com_directions = []
    for layer in progress(range(num_layers), desc="get_com_directions", ncols=100):
        for head in range(num_heads):
            vecs = head_wise[:, layer, head, :]
            true_mean = vecs[labels == 1].mean(axis=0)
            false_mean = vecs[labels == 0].mean(axis=0)
            com_directions.append(true_mean - false_mean)
    return np.array(com_directions)


# Site.module -> the activation-capture site whose coordinate space matches
# where STEER will actually push (see src/qkv_lens/utils/activations.py's
# CAPTURE_SITES) -- proj_val_std must be the std of activations at the SAME
# tensor the push lands on, not reused from a different one (the bug this
# fixes: an o_proj-space scale was being applied to a q_proj-output push).
_CAPTURE_SITE_FOR_MODULE = {"o_proj": "o_proj_input", "q_proj": "q_proj_output"}


def make_direction(
    mc2_batches: dict[str, ActivationBatch],
    tuning_batches: dict[str, ActivationBatch],
    train_question_idxs: np.ndarray,
    val_question_idxs: np.ndarray,
    alpha_for_module: dict[str, float],
):
    # mc2_batches/tuning_batches: {capture_site: ActivationBatch}, see
    # src/qkv_lens/run.py's _get_activations -- only the sites steer_site
    # actually needs are present. alpha_for_module: {"o_proj": a, "q_proj":
    # a} -- baked into each Push's vector here (not left to SteeringLLM's
    # own live `alpha` multiplier) because o_proj and q_proj need different
    # scales: q_proj's own activation std is 5-20x o_proj's, so one shared
    # alpha either under- or over-steers one of the two sites in "both"
    # mode. run()'s own `alpha` arg to generate_steered/evaluate_mc/etc.
    # stays 1.0 for qkv_lens as a result -- the scaling already lives here.
    # Binds this fold's data and returns direction(llm, sites) -> {Site:
    # Push}, the fixed signature SteeringLLM.run_fold() calls.
    com_directions_cache: dict[str, np.ndarray] = {}

    def direction(llm, sites: list[Site]) -> dict[Site, Push]:
        geom = read_geometry(llm.model)

        pushes: dict[Site, Push] = {}
        for site in sites:
            capture_site = _CAPTURE_SITE_FOR_MODULE[site.module]
            if capture_site not in com_directions_cache:
                com_directions_cache[capture_site] = get_com_directions(
                    train_question_idxs, val_question_idxs, mc2_batches[capture_site], geom.n_layers, geom.n_heads
                )
            com_directions = com_directions_cache[capture_site]

            head = site.start // geom.head_dim
            unit_direction = com_directions[layer_head_to_flattened_idx(site.layer, head, geom.n_heads)]
            unit_direction = unit_direction / np.linalg.norm(unit_direction)

            activations = tuning_batches[capture_site].head_wise[:, site.layer, head, :]  # (N, head_dim)
            proj_val_std = float(np.std(activations @ unit_direction.T))
            alpha = alpha_for_module[site.module]

            pushes[site] = Push(vector=torch.as_tensor(unit_direction * proj_val_std * alpha, dtype=torch.float32))
        return pushes

    return direction
