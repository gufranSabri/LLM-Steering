from __future__ import annotations

from contextlib import contextmanager

import torch

from src._vendor.qkv_hooks import get_decoder_layers
from src.common import Pushes


def _projection(model, site: str, layer: int) -> torch.nn.Module:
    return getattr(get_decoder_layers(model)[layer].self_attn, f"{site}_proj")


def layer_vectors(model, pushes: Pushes) -> dict[str, dict[int, torch.Tensor]]:
    # {site: {layer: the pushes of its heads side by side, zero for heads that are not pushed}}
    out: dict[str, dict[int, torch.Tensor]] = {}
    for site, by_head in pushes.items():
        by_layer = out.setdefault(site, {})
        for (layer, head), v in by_head.items():
            projection = _projection(model, site, layer)
            width = projection.in_features if site == "o" else projection.out_features
            by_layer.setdefault(layer, torch.zeros(width))[head * len(v) : (head + 1) * len(v)] = v
    return out


@contextmanager
def added(model, vectors: dict[str, dict[int, torch.Tensor]], skip_prompt: bool):
    # "o" is added to the o_proj input, "q" and "v" to the q_proj and v_proj output (before RoPE).
    handles = []
    for site, by_layer in vectors.items():
        for layer, vector in by_layer.items():
            state = {"calls": 0}

            def edit(x, vector=vector, state=state):
                state["calls"] += 1
                if not skip_prompt:
                    return x + vector
                if state["calls"] == 1:
                    return x
                x = x.clone()
                x[:, 0:1] = x[:, 0:1] + vector
                return x

            projection = _projection(model, site, layer)
            if site == "o":
                handles.append(projection.register_forward_pre_hook(lambda _m, args, edit=edit: (edit(args[0]), *args[1:])))
            else:
                handles.append(projection.register_forward_hook(lambda _m, _args, out, edit=edit: edit(out)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
