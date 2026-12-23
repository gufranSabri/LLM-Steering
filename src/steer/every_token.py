# As LoFiT's bias and DISCO's ForwardHookInject: every token, the prompt included.

from __future__ import annotations

from dataclasses import dataclass

from src.common import combined, require
from src.steer.hooks import added, layer_vectors


@dataclass
class Settings:
    method: str = "every_token"
    alpha: float = 1.0

    def validate(self) -> None:
        require(self.alpha > 0, "steer.alpha must be > 0")


def steer(lm, parts, settings: Settings) -> tuple:
    vectors = {site: {layer: (settings.alpha * v).to(device=lm.device, dtype=lm.model.dtype) for layer, v in by_layer.items()}
               for site, by_layer in layer_vectors(lm.model, combined(parts)).items()}
    return (lambda _q, _u, _generation: added(lm.model, vectors, skip_prompt=False)), {}
