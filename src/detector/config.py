from __future__ import annotations

from dataclasses import dataclass


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


@dataclass
class DetectorConfig:
    samples: int = 12
    temperature: float = 0.7
    top_p: float = 0.95
    capture_batch_size: int = 16

    embed_dim: int = 2048
    lstm_hidden: int = 2048
    dropout: float = 0.3
    lr: float = 1e-4
    projection_lr_scale: float = 0.1
    weight_decay: float = 1e-4
    epochs: int = 20
    lr_decay_start: int = 5
    patience: int = 8
    batch_size: int = 8

    probe_layers: str = "4,8,12,16,20,24,28,32"
    probe_cs: str = "0.001,0.01,0.1,1"
    text_cs: str = "0.1,1,10,100"
    bootstrap: int = 1000

    @property
    def layers(self) -> list[int]:
        return [int(x) for x in _floats(self.probe_layers)]

    @property
    def cs(self) -> list[float]:
        return _floats(self.probe_cs)

    @property
    def text_c(self) -> list[float]:
        return _floats(self.text_cs)

    def validate(self) -> None:
        for name in ("samples", "capture_batch_size", "embed_dim", "lstm_hidden", "epochs", "patience", "batch_size", "bootstrap"):
            if getattr(self, name) < 1:
                raise ValueError(f"detector.{name} must be >= 1")
        if self.batch_size < 2:
            raise ValueError("detector.batch_size must be >= 2: the detector's BatchNorm needs two answers")
        if not self.layers or not self.cs or not self.text_c:
            raise ValueError("detector.probe_layers, probe_cs and text_cs must each list at least one value")
        if not 0.0 < self.top_p <= 1.0 or self.temperature <= 0:
            raise ValueError("detector.top_p must be in (0, 1] and detector.temperature > 0")


METHOD_CONFIG = DetectorConfig
