from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig


@dataclass
class RealItiConfig(RealRankingConfig):
    # validate_2fold.py --method REAL --num_heads 48 --alpha 15 --use_center_of_mass
    alpha: float = 15.0
    adaptive_strength: bool = True

    def validate(self) -> None:
        super().validate()
        if self.alpha <= 0:
            raise ValueError("real_iti.alpha must be > 0")


METHOD_CONFIG = RealItiConfig
