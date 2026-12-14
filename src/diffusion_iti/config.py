from __future__ import annotations

from dataclasses import dataclass

from src.real_common.per_head import RankedItiConfig


@dataclass
class DiffusionItiConfig(RankedItiConfig):
    # Per head: a denoiser on the true rows and one on the false rows, trained across noise levels sigma_min..sigma_max.
    hidden: int = 128
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    sigma_min: float = 0.1
    sigma_max: float = 1.0
    eval_levels: int = 5

    def validate(self) -> None:
        super().validate()
        if not 0 < self.sigma_min < self.sigma_max:
            raise ValueError("diffusion_iti needs 0 < sigma_min < sigma_max")
        if self.epochs < 1 or self.batch_size < 1 or self.hidden < 1 or self.eval_levels < 1:
            raise ValueError("diffusion_iti.epochs, batch_size, hidden and eval_levels must be >= 1")


METHOD_CONFIG = DiffusionItiConfig
