from __future__ import annotations

from dataclasses import dataclass

POOLS = ("mean", "max")


@dataclass
class QkvLensConfig:
    num_heads: int = 48
    alpha: float = 15.0
    attribution_n_examples: int = 100
    direction_n_clusters: int = 2
    locate_n_clusters: int = 1
    locate_token_pool: str = "mean"
    locate_example_pool: str = "mean"

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("qkv_lens.num_heads must be >= 1")
        if self.alpha <= 0:
            raise ValueError("qkv_lens.alpha must be > 0")
        if self.attribution_n_examples < 1:
            raise ValueError("qkv_lens.attribution_n_examples must be >= 1")
        if self.direction_n_clusters < 1 or self.locate_n_clusters < 1:
            raise ValueError("qkv_lens.direction_n_clusters and locate_n_clusters must be >= 1")
        if self.locate_token_pool not in POOLS or self.locate_example_pool not in POOLS:
            raise ValueError(f"qkv_lens.locate_token_pool and locate_example_pool must be one of {POOLS}")


METHOD_CONFIG = QkvLensConfig
