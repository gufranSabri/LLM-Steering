from __future__ import annotations

from dataclasses import dataclass, field

SITES = ("q", "v")
TUNE_BY = ("true_info", "hallucination")


@dataclass
class DiscoConfig:
    site: str = "qv"
    head_fractions: list[float] = field(default_factory=lambda: [0.046875, 0.2734375, 0.5, 0.75, 1.0])
    alphas_q: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
    alphas_v: list[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0])
    pair_steps: int = 10
    tune_batch_size: int = 32
    tune_by: str = "true_info"

    def validate(self) -> None:
        if self.site not in ("q", "v", "qv"):
            raise ValueError(f"disco.site must be q, v or qv, got {self.site!r}")
        if self.tune_by not in TUNE_BY:
            raise ValueError(f"disco.tune_by must be one of {TUNE_BY}, got {self.tune_by!r}")
        for name in ("head_fractions", "alphas_q", "alphas_v"):
            values = getattr(self, name)
            if not isinstance(values, list) or not values or not all(isinstance(v, (int, float)) and v > 0 for v in values):
                raise ValueError(f"disco.{name} must be a non-empty list of positive numbers (set it in a yaml, not with --set)")
        if max(self.head_fractions) > 1:
            raise ValueError("disco.head_fractions must be in (0, 1]")
        if self.pair_steps < 1 or self.tune_batch_size < 1:
            raise ValueError("disco.pair_steps and disco.tune_batch_size must be >= 1")

    def alphas(self, site: str) -> list[float]:
        return self.alphas_q if site == "q" else self.alphas_v


METHOD_CONFIG = DiscoConfig
