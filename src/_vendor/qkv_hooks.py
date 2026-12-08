# Architecture-agnostic access to a HuggingFace causal LM's geometry and decoder layers.

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn


@dataclass
class ModelGeometry:
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int


def read_geometry(model) -> ModelGeometry:
    cfg = model.config
    cfg = getattr(cfg, "text_config", cfg)
    n_heads = cfg.num_attention_heads
    hidden = cfg.hidden_size
    return ModelGeometry(
        n_layers=cfg.num_hidden_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=getattr(cfg, "num_key_value_heads", None) or n_heads,
        head_dim=getattr(cfg, "head_dim", None) or hidden // n_heads,
    )


def get_decoder_layers(model) -> nn.ModuleList:
    for path in ("model.layers", "model.model.layers", "transformer.h", "model.decoder.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, (nn.ModuleList, list)):
            return obj
    raise AttributeError("could not locate decoder layers (model.layers / model.model.layers / transformer.h / model.decoder.layers)")

