from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig


@dataclass
class PhasedConfig(RealRankingConfig):
    opening_tokens: int = 4
    mask: str = "learned"
    sites: str = "qkv"
    pushes_per_phase: int = 32
    refusal_pairs: bool = False
    mask_epochs: int = 5

    dpo_beta: float = 0.5
    sigma_v: float = 1e-3
    bias_lr: float = 1e-2
    bias_epochs: int = 5
    bias_batch_size: int = 8

    def validate(self) -> None:
        super().validate()
        if self.mask not in ("learned", "real"):
            raise ValueError(f"phased.mask must be learned or real, got {self.mask!r}")
        if not self.sites or set(self.sites) - set("qkv") or len(set(self.sites)) != len(self.sites):
            raise ValueError(f"phased.sites must be distinct letters of qkv, got {self.sites!r}")
        if self.opening_tokens < 0:
            raise ValueError("phased.opening_tokens must be >= 0")
        for name in ("pushes_per_phase", "mask_epochs", "bias_epochs", "bias_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"phased.{name} must be >= 1")
        for name in ("dpo_beta", "sigma_v", "bias_lr"):
            if getattr(self, name) <= 0:
                raise ValueError(f"phased.{name} must be > 0")

    @property
    def phases(self) -> int:
        return 2 if self.opening_tokens else 1


METHOD_CONFIG = PhasedConfig
