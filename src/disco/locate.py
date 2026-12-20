# LOCATE and DIRECTION as DISCO's head_stats, apply_head_mask and create_mean_difference: mean difference on train answers,
# heads ranked by nearest-class-mean accuracy on validation answers.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.protocol.features import ActivationBatch


@dataclass
class SiteStats:
    diff: np.ndarray
    accuracy: np.ndarray

    def top(self, k: int) -> list[tuple[int, int]]:
        # Ties go head first, then layer, as pandas' stack().nlargest() breaks them in DISCO's code.
        num_layers = self.accuracy.shape[0]
        order = np.argsort(-self.accuracy.T.ravel(), kind="stable")[:k]
        return [(int(i % num_layers), int(i // num_layers)) for i in order]


def site_stats(batch: ActivationBatch, train_idxs: np.ndarray, val_idxs: np.ndarray) -> SiteStats:
    train, val = np.isin(batch.question_idx, train_idxs), np.isin(batch.question_idx, val_idxs)
    mean_true = batch.head_wise[train & (batch.labels == 1)].mean(axis=0, dtype=np.float64)
    mean_false = batch.head_wise[train & (batch.labels == 0)].mean(axis=0, dtype=np.float64)
    diff = mean_true - mean_false

    val_true, val_false = batch.head_wise[val & (batch.labels == 1)], batch.head_wise[val & (batch.labels == 0)]
    n = min(len(val_true), len(val_false))
    midpoint = ((mean_true + mean_false) / 2 * diff).sum(-1)

    def called_true(acts: np.ndarray) -> np.ndarray:
        # Nearer to the true mean than to the false one, for every head at once.
        return np.einsum("nlhd,lhd->nlh", acts[:n].astype(np.float64), diff) >= midpoint

    accuracy = (called_true(val_true).sum(0) + (~called_true(val_false)).sum(0)) / (2 * n)
    return SiteStats(diff, accuracy)


def push_vectors(stats: SiteStats, k: int, alpha: float) -> dict[int, torch.Tensor]:
    # Only the top k heads, as the paper says; DISCO's released mask leaves every head on in layers with no top-k head.
    _, num_heads, head_dim = stats.diff.shape
    vectors: dict[int, torch.Tensor] = {}
    for layer, head in stats.top(k):
        vector = vectors.setdefault(layer, torch.zeros(num_heads, head_dim))
        vector[head] = alpha * torch.from_numpy(stats.diff[layer, head]).float()
    return {layer: vector.flatten() for layer, vector in vectors.items()}
