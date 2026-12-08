# DIRECTION as REAL_ICLR validate_2fold.py --use_center_of_mass: per layer, strength * unit mass-mean direction * tuning std.

from __future__ import annotations

import numpy as np
import torch


def com_direction(separated_acts: list, separated_labels: list, usable_idxs: np.ndarray, layer: int, head: int) -> np.ndarray:
    acts = np.concatenate([separated_acts[i][:, layer, head, :] for i in usable_idxs], axis=0)
    labels = np.concatenate([separated_labels[i] for i in usable_idxs], axis=0)
    return np.mean(acts[labels == 1], axis=0) - np.mean(acts[labels == 0], axis=0)


def layer_directions(weighted_heads: list, features, train_idxs, val_idxs, num_heads: int, head_dim: int) -> dict[int, torch.Tensor]:
    # weighted_heads: [((layer, head), strength)] -- 1.0 for ITI, s/s_max for REAL (paper Eq. 11).
    usable_idxs = np.concatenate([train_idxs, val_idxs], axis=0)
    by_layer: dict[int, list] = {}
    for (layer, head), strength in weighted_heads:
        by_layer.setdefault(layer, []).append((head, strength))

    directions = {}
    for layer, heads in by_layer.items():
        direction = torch.zeros(head_dim * num_heads)
        for head, strength in heads:
            d = torch.tensor(com_direction(features.separated_acts, features.separated_labels, usable_idxs, layer, head), dtype=torch.float32)
            d = d / torch.norm(d)
            activations = torch.tensor(features.tuning_head_wise[:, layer, head, :], dtype=torch.float32)
            direction[head * head_dim : (head + 1) * head_dim] = strength * d * torch.std(activations @ d)
        directions[layer] = direction
    return directions
