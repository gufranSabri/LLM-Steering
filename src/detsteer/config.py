from __future__ import annotations

from dataclasses import dataclass

from src.real_common.config import RealRankingConfig
from src.real_common.steering import SteerConfig

VARIANTS = ("heads", "weights", "ownneg", "scale", "loop", "direction", "detloss")


@dataclass
class DetSteerConfig(SteerConfig, RealRankingConfig):
    variant: str = "heads"
    detector_config: str = "configs/detector.yaml"
    probe_cs: str = "0.001,0.01,0.1,1"
    head_c: float = 1.0
    capture_batch_size: int = 16
    max_scale: float = 2.0
    weight_floor: float = 0.5
    crossfit_parts: int = 5
    detloss_weight: float = 1.0
    detloss_micro_batch: int = 2
    loop_skip_tokens: int = 3

    def validate(self) -> None:
        SteerConfig.validate(self)
        RealRankingConfig.validate(self)
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.variant != "direction" and self.steer != "lofit":
            raise ValueError("every variant but direction steers with LoFiT biases: set steer=lofit")

    @property
    def cs(self) -> list[float]:
        return [float(c) for c in self.probe_cs.split(",")]


METHOD_CONFIG = DetSteerConfig
