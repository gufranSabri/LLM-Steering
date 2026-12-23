# As DISCO's create_mean_difference: the raw average true minus average false query or value of the train answers.

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.common import Direction, Ranking, at_site, require
from src.locate.disco import fold_stats


@dataclass
class Settings:
    method: str = "disco"
    sites: str = "qv"

    def validate(self) -> None:
        require(self.sites in ("q", "v", "qv"), f"direction.sites must be q, v or qv, got {self.sites!r}")


def compute(ctx, picked: list[Ranking], settings: Settings) -> list[Direction]:
    out = []
    for ranking, stats in zip(picked, fold_stats(ctx)):
        pushes = {site: {head: torch.from_numpy(stats[site].diff[head]).float() for head, _ in at_site(ranking, site)} for site in settings.sites}
        out.append(Direction(sorted({head for by_head in pushes.values() for head in by_head}), [(pushes, 1.0)]))
    return out
