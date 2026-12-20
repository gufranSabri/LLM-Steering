from __future__ import annotations

from dataclasses import dataclass, field

from src.disco.config import TUNE_BY
from src.real_common.config import RealRankingConfig


@dataclass
class QKVLensConfig(RealRankingConfig):
    site: str = "qv"
    weights: str = "lens"
    tune_by: str = "hallucination"
    tune_batch_size: int = 32

    parts: int = 5
    embed_dim: int = 2048
    lstm_hidden: int = 2048
    dropout: float = 0.3
    detector_lr: float = 1e-4
    projection_lr_scale: float = 0.1
    weight_decay: float = 1e-4
    detector_epochs: int = 20
    lr_decay_start: int = 5
    patience: int = 8
    detector_batch_size: int = 8
    ig_steps: int = 32
    weight_mix: float = 0.5
    capture_batch_size: int = 32

    num_heads: int = 32
    dpo_beta: float = 0.5
    sigma_v: float = 1e-3
    bias_lr: float = 1e-2
    bias_lrs_q: list[float] = field(default_factory=lambda: [0.01, 0.03, 0.1])
    bias_epochs: int = 5
    bias_batch_size: int = 8

    def validate(self) -> None:
        RealRankingConfig.validate(self)
        for name, allowed in (("site", ("q", "v", "qv")), ("weights", ("lens", "equal")), ("tune_by", TUNE_BY)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"qkv_lens.{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.parts < 3:
            raise ValueError("qkv_lens.parts must be >= 3: one part to weight, one to stop training on, the rest to train on")
        if not 0.0 <= self.weight_mix <= 1.0:
            raise ValueError("qkv_lens.weight_mix must be in [0, 1]")
        if not isinstance(self.bias_lrs_q, list) or not self.bias_lrs_q or not all(isinstance(v, (int, float)) and v > 0 for v in self.bias_lrs_q):
            raise ValueError("qkv_lens.bias_lrs_q must be a non-empty list of positive numbers (set it in a yaml, not with --set)")
        for name in ("tune_batch_size", "detector_epochs", "detector_batch_size", "ig_steps", "capture_batch_size", "num_heads", "bias_epochs",
                     "bias_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"qkv_lens.{name} must be >= 1")


METHOD_CONFIG = QKVLensConfig
