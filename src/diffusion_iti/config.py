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
    compress: str = "none"  # none | pca | ae
    latent_dim: int = 16
    segments: int = 1

    def validate(self) -> None:
        super().validate()
        if not 0 < self.sigma_min < self.sigma_max:
            raise ValueError("diffusion_iti needs 0 < sigma_min < sigma_max")
        if self.epochs < 1 or self.batch_size < 1 or self.hidden < 1 or self.eval_levels < 1:
            raise ValueError("diffusion_iti.epochs, batch_size, hidden and eval_levels must be >= 1")
        if self.compress not in ("none", "pca", "ae"):
            raise ValueError(f"diffusion_iti.compress must be none, pca or ae, got {self.compress!r}")
        if self.latent_dim < 1 or self.segments < 1:
            raise ValueError("diffusion_iti.latent_dim and segments must be >= 1")
        if self.compress != "none" and self.latent_dim % self.segments:
            raise ValueError("diffusion_iti.latent_dim must be a multiple of segments")

    def settings(self) -> dict:
        s = super().settings()
        if self.compress == "none" and self.segments == 1:
            # Scores computed before compress/latent_dim/segments existed keep their cache key.
            for k in ("compress", "latent_dim", "segments"):
                s.pop(k)
        return s


METHOD_CONFIG = DiffusionItiConfig
