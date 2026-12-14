from __future__ import annotations

from dataclasses import dataclass

from src.real_common.per_head import RankedItiConfig


@dataclass
class QkvLensItiConfig(RankedItiConfig):
    # QKV-Lens's detector and training defaults (QKV-Lens/configs/default.yaml); attribution magnitudes aren't calibrated, so strength 1.0 like ITI.
    adaptive_strength: bool = False
    embed_dim: int = 2048
    dropout: float = 0.3
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    epochs: int = 20
    patience: int = 8
    val_fraction: float = 0.1
    ig_steps: int = 32

    def validate(self) -> None:
        super().validate()
        if not 0 < self.val_fraction < 1:
            raise ValueError("qkvlens_iti.val_fraction must be in (0, 1)")
        if min(self.embed_dim, self.batch_size, self.epochs, self.patience, self.ig_steps) < 1:
            raise ValueError("qkvlens_iti.embed_dim, batch_size, epochs, patience and ig_steps must be >= 1")


METHOD_CONFIG = QkvLensItiConfig
