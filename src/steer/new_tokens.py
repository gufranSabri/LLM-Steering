# As REAL_ICLR runs ITI through pyvene: every token when scoring answers, only the newly written tokens when generating, in fp16.

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.common import combined, require
from src.steer.hooks import added, layer_vectors


@dataclass
class Settings:
    method: str = "new_tokens"
    alpha: float = 1.0

    def validate(self) -> None:
        require(self.alpha > 0, "steer.alpha must be > 0")


def steer(lm, parts, settings: Settings) -> tuple:
    vectors = {site: {layer: v.to(device=lm.device, dtype=torch.float16) * settings.alpha for layer, v in by_layer.items()}
               for site, by_layer in layer_vectors(lm.model, combined(parts)).items()}
    return (lambda _q, _u, generation: added(lm.model, vectors, skip_prompt=generation)), {}
