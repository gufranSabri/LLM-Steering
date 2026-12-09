from __future__ import annotations

from dataclasses import dataclass

SITES = ("o", "q")
TOKENS = ("last", "all")
PROMPTS = ("bare", "steer")
SELECTIONS = ("detector", "random", "run")


@dataclass
class QkvRealConfig:
    sites: str = "o"
    tokens: str = "last"
    prompt: str = "bare"
    k: int = 8
    num_heads: int = 48
    selection: str = "detector"
    selection_run: str = ""
    random_layers: str = "8-19"
    alphas: str = "5,10,15"
    max_degenerate: float = 0.05
    score_ratio: float = 0.2
    early_stop_ratio: float = 0.1
    hidden: int = 32
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 6

    def site_list(self) -> tuple[str, ...]:
        return tuple(s.strip() for s in self.sites.split(","))

    def alpha_list(self) -> list[float]:
        return [float(a) for a in self.alphas.split(",")]

    def layer_range(self) -> tuple[int, int]:
        lo, hi = self.random_layers.split("-")
        return int(lo), int(hi)

    def validate(self) -> None:
        sites = self.site_list()
        if not sites or not set(sites) <= set(SITES) or len(set(sites)) != len(sites):
            raise ValueError(f"qkv_real.sites must be distinct entries of {SITES}, got {self.sites!r}")
        for name, value, allowed in (("tokens", self.tokens, TOKENS), ("prompt", self.prompt, PROMPTS), ("selection", self.selection, SELECTIONS)):
            if value not in allowed:
                raise ValueError(f"qkv_real.{name} must be one of {allowed}, got {value!r}")
        if self.selection != "detector" and len(sites) != 1:
            raise ValueError("qkv_real.selection random/run needs exactly one site")
        if self.selection == "run" and not self.selection_run:
            raise ValueError("qkv_real.selection=run needs qkv_real.selection_run")
        lo, hi = self.layer_range()
        if not 0 <= lo <= hi:
            raise ValueError(f"qkv_real.random_layers must be lo-hi, got {self.random_layers!r}")
        if not self.alpha_list() or min(self.alpha_list()) <= 0:
            raise ValueError("qkv_real.alphas must be positive")
        if self.k < 1 or self.num_heads < 1 or self.hidden < 1 or self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("qkv_real.k, num_heads, hidden, batch_size, max_epochs and patience must be >= 1")
        for name in ("score_ratio", "early_stop_ratio"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"qkv_real.{name} must be in (0, 1)")


METHOD_CONFIG = QkvRealConfig
