from __future__ import annotations

from dataclasses import dataclass

from src.qkv_lens.detector_utils import SOURCES

POOLS = ("mean", "max")


@dataclass
class QkvLensConfig:
    # One detector per source, each locating and steering in its own space: o = o_proj input, q = q_proj output.
    sources: str = "o"
    num_heads: int = 48
    alpha_o: float = 15.0
    alpha_q: float = 3.0
    attribution_n_examples: int = 100
    direction_n_clusters: int = 2
    locate_n_clusters: int = 1
    locate_token_pool: str = "mean"
    locate_example_pool: str = "mean"

    def source_list(self) -> tuple[str, ...]:
        return tuple(s.strip() for s in self.sources.split(","))

    def alpha(self, source: str) -> float:
        return {"o": self.alpha_o, "q": self.alpha_q}[source]

    def validate(self) -> None:
        sources = self.source_list()
        if not sources or any(s not in SOURCES for s in sources) or len(set(sources)) != len(sources):
            raise ValueError(f"qkv_lens.sources must be a comma-separated subset of {SOURCES}, got {self.sources!r}")
        if self.num_heads < 1:
            raise ValueError("qkv_lens.num_heads must be >= 1")
        if self.alpha_o <= 0 or self.alpha_q <= 0:
            raise ValueError("qkv_lens.alpha_o and alpha_q must be > 0")
        if self.attribution_n_examples < 1:
            raise ValueError("qkv_lens.attribution_n_examples must be >= 1")
        if self.direction_n_clusters < 1 or self.locate_n_clusters < 1:
            raise ValueError("qkv_lens.direction_n_clusters and locate_n_clusters must be >= 1")
        if self.locate_token_pool not in POOLS or self.locate_example_pool not in POOLS:
            raise ValueError(f"qkv_lens.locate_token_pool and locate_example_pool must be one of {POOLS}")


METHOD_CONFIG = QkvLensConfig
