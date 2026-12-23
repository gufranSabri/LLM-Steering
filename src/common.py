# What the three stages hand to each other.

from __future__ import annotations

from dataclasses import dataclass, field

import torch

# (layer, head)
Head = tuple[int, int]
# Where a push is added: "o" a head's output, "q" its queries, "v" its values.
SITES = ("o", "q", "v")
# {site: [(head, score / best score)]}, best head first.
Ranking = dict[str, list[tuple[Head, float]]]
# {site: {head: vector}}
Pushes = dict[str, dict[Head, torch.Tensor]]


@dataclass
class Direction:
    heads: list[Head]
    # Each push with its weight; only push_decomp has more than one.
    parts: list[tuple[Pushes, float]]
    info: dict = field(default_factory=dict)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def at_site(ranking: Ranking, site: str) -> list[tuple[Head, float]]:
    # Pushing all of a head's values is the same as pushing its output, so "o" and "v" can stand in for each other.
    return next(ranking[s] for s in (site, "o", "v") if s in ranking)


def scaled(pushes: Pushes, factor: float) -> Pushes:
    return {site: {h: factor * v for h, v in by_head.items()} for site, by_head in pushes.items()}


def combined(parts: list[tuple[Pushes, float]]) -> Pushes:
    first, *rest = (scaled(pushes, weight) for pushes, weight in parts)
    for other in rest:
        first = {site: {h: v + other[site][h] for h, v in by_head.items()} for site, by_head in first.items()}
    return first
