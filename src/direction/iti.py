# As REAL_ICLR validate_2fold.py --use_center_of_mass: average true minus average false output, unit length, times the head's spread along it.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.common import Direction, Head, Ranking, at_site


@dataclass
class Settings:
    method: str = "iti"
    adaptive_strength: bool = False

    def validate(self) -> None:
        pass


def com_direction(separated_acts: list, separated_labels: list, usable_idxs: np.ndarray, layer: int, head: int) -> np.ndarray:
    acts = np.concatenate([separated_acts[i][:, layer, head, :] for i in usable_idxs], axis=0)
    labels = np.concatenate([separated_labels[i] for i in usable_idxs], axis=0)
    return np.mean(acts[labels == 1], axis=0) - np.mean(acts[labels == 0], axis=0)


def head_push(features, usable_idxs: np.ndarray, head: Head, strength: float) -> torch.Tensor:
    d = torch.tensor(com_direction(features.separated_acts, features.separated_labels, usable_idxs, *head), dtype=torch.float32)
    d = d / torch.norm(d)
    activations = torch.tensor(features.tuning_head_wise[:, head[0], head[1], :], dtype=torch.float32)
    return strength * d * torch.std(activations @ d)


def compute(ctx, picked: list[Ranking], settings: Settings) -> list[Direction]:
    out = []
    for fold, ranking in zip(ctx.folds, picked):
        usable_idxs = np.concatenate([fold.train, fold.val], axis=0)
        strengths = {head: score if settings.adaptive_strength else 1.0 for head, score in at_site(ranking, "o")}
        pushes = {head: head_push(ctx.features(), usable_idxs, head, strength) for head, strength in strengths.items()}
        out.append(Direction(list(pushes), [({"o": pushes}, 1.0)], {"strengths": list(strengths.values())}))
    return out
