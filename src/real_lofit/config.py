from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig


@dataclass
class RealLofitConfig(RealRankingConfig):
    # REAL_LoFiT: top-32 REAL heads, bias-tuned as lofit_trainer.py --lofit_component v --lr 1e-2 --train_batch 8 --num_epoch 5.
    num_heads: int = 32
    dpo_beta: float = 0.5
    sigma_v: float = 1e-3
    bias_lr: float = 1e-2
    bias_epochs: int = 5
    bias_batch_size: int = 8

    def validate(self) -> None:
        super().validate()
        if self.dpo_beta <= 0:
            raise ValueError("real_lofit.dpo_beta must be > 0")
        if self.bias_epochs < 1 or self.bias_batch_size < 1:
            raise ValueError("real_lofit.bias_epochs and bias_batch_size must be >= 1")


METHOD_CONFIG = RealLofitConfig
