from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RealRankingConfig:
    # OneForAll.py as run in the README: --codebook 32 --units 8 --c_loss_scale 0.001 --epochs_vq 20 --epochs_gru 10 --batch_size 32.
    num_heads: int = 48
    codebook: int = 32
    units: int = 8
    per_ratio: float = 0.0
    epochs_vq: int = 20
    epochs_gru: int = 10
    batch_size: int = 32
    c_loss_scale: float = 1e-3
    lr_vq: float = 1e-3
    lr_gru: float = 1e-3
    num_workers: int = 8
    head_sorted_dir: str = ""
    ranking_model_name: str = ""

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if self.codebook < 1 or self.units < 1:
            raise ValueError("codebook and units must be >= 1")
        if self.epochs_vq < 1 or self.epochs_gru < 1:
            raise ValueError("epochs_vq and epochs_gru must be >= 1")
        if self.num_workers < 1:
            raise ValueError("num_workers must be >= 1")
