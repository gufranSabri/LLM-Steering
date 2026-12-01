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


def make_direction(
    mc2_batch: ActivationBatch,
    tuning_batch: ActivationBatch,
    train_question_idxs: np.ndarray,
    val_question_idxs: np.ndarray,
):
    # Binds this fold's data and returns direction(llm, sites) -> {Site: Push},
    # the fixed signature SteeringLLM.run_fold() calls.
    def direction(llm, sites: list[Site]) -> dict[Site, Push]:
        geom = read_geometry(llm.model)
        com_directions = get_com_directions(
            train_question_idxs, val_question_idxs, mc2_batch, geom.n_layers, geom.n_heads
        )

        pushes: dict[Site, Push] = {}
        for site in sites:
            head = site.start // geom.head_dim
            unit_direction = com_directions[layer_head_to_flattened_idx(site.layer, head, geom.n_heads)]
            unit_direction = unit_direction / np.linalg.norm(unit_direction)

            activations = tuning_batch.head_wise[:, site.layer, head, :]  # (N, head_dim)
            proj_val_std = float(np.std(activations @ unit_direction.T))

            pushes[site] = Push(vector=torch.as_tensor(unit_direction * proj_val_std, dtype=torch.float32))
        return pushes

    return direction
