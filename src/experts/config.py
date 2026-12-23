from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig

MIXES = ("output", "inside")


@dataclass
class ExpertsConfig(RealRankingConfig):
    truth_weight: float = 1.0
    info_weight: float = 1.0
    mix: str = "output"
    mirror: bool = True
    cutoff: float = 0.1

    num_heads: int = 32
    sites: str = "qv"

    reason_tries: int = 3
    write_temperature: float = 1.0
    write_top_p: float = 0.9
    write_batch_size: int = 32

    truth_epochs: int = 5
    info_epochs: int = 3
    beta: float = 0.5
    sigma: float = 1e-3
    lr: float = 1e-2
    pair_batch_size: int = 8
    micro_batch_size: int = 16

    def validate(self) -> None:
        RealRankingConfig.validate(self)
        if self.mix not in MIXES:
            raise ValueError(f"experts.mix must be one of {MIXES}, got {self.mix!r}")
        if self.sites not in ("q", "v", "qv"):
            raise ValueError(f"experts.sites must be q, v or qv, got {self.sites!r}")
        if min(self.truth_weight, self.info_weight) < 0 or self.truth_weight + self.info_weight == 0:
            raise ValueError("experts.truth_weight and info_weight must be >= 0, and one of them > 0")
        if not 0.0 < self.cutoff < 1.0:
            raise ValueError("experts.cutoff must be in (0, 1)")
        if self.reason_tries < 2 or self.pair_batch_size < 2:
            raise ValueError("experts.reason_tries and pair_batch_size must be >= 2")
        for name in ("num_heads", "write_batch_size", "truth_epochs", "info_epochs", "micro_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"experts.{name} must be >= 1")
        for name in ("beta", "lr"):
            if getattr(self, name) <= 0:
                raise ValueError(f"experts.{name} must be > 0")


METHOD_CONFIG = ExpertsConfig
