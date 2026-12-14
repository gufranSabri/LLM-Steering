from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig
from src.real_common.steering import SteerConfig


@dataclass
class RealItiConfig(SteerConfig, RealRankingConfig):
    # steer=iti: validate_2fold.py --method REAL --num_heads 48 --alpha 15 --use_center_of_mass. steer=lofit: REAL_LoFiT.

    def validate(self) -> None:
        SteerConfig.validate(self)
        RealRankingConfig.validate(self)


METHOD_CONFIG = RealItiConfig
