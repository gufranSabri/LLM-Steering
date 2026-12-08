from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ItiConfig:
    # validate_2fold.py --method iti --num_heads 48 --alpha 15 --use_center_of_mass
    num_heads: int = 48
    alpha: float = 15.0

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("iti.num_heads must be >= 1")
        if self.alpha <= 0:
            raise ValueError("iti.alpha must be > 0")


METHOD_CONFIG = ItiConfig
