# REAL_ICLR's pyvene ITI_Intervener (additive) and LoFiT's per-head bias (attn_output = (A+1)*z + v, A=0) on the o_proj input, and DISCO's push on the q_proj/v_proj output.

from __future__ import annotations

from contextlib import contextmanager

import torch

from src._vendor.qkv_hooks import get_decoder_layers


def _o_proj(model, layer: int) -> torch.nn.Module:
    return get_decoder_layers(model)[layer].self_attn.o_proj


@contextmanager
def additive_intervention(model, layer_directions: dict[int, torch.Tensor], alpha: float, generation: bool):
    # pyvene forward (no unit_locations) edits every position; pyvene generate skips the prompt call and edits position 0 of each decode step.
    handles = []
    for layer, direction in layer_directions.items():
        target = _o_proj(model, layer)
        action = direction.to(device=target.weight.device, dtype=torch.float16) * alpha
        state = {"calls": 0}

        def hook(_module, args, action=action, state=state):
            state["calls"] += 1
            x = args[0]
            if not generation:
                return (x + action, *args[1:])
            if state["calls"] == 1:
                return None
            x = x.clone()
            x[:, 0:1] = x[:, 0:1] + action
            return (x, *args[1:])

        handles.append(target.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def bias_intervention(model, biases: dict[tuple[int, int], torch.Tensor], head_dim: int):
    by_layer: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for (layer, head), v in biases.items():
        by_layer.setdefault(layer, []).append((head, v))
    handles = []
    for layer, heads in by_layer.items():
        def hook(_module, args, heads=heads):
            x = args[0].clone()
            for head, v in heads:
                s = slice(head * head_dim, (head + 1) * head_dim)
                x[:, :, s] = x[:, :, s] + v
            return (x, *args[1:])

        handles.append(_o_proj(model, layer).register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def projection_intervention(model, pushes: dict[str, dict[int, torch.Tensor]]):
    # {"q" or "v": {layer: vector}}, added pre-RoPE at every position, prompt included, as DISCO's ForwardHookInject does.
    handles = []
    for site, by_layer in pushes.items():
        for layer, vector in by_layer.items():
            projection = getattr(get_decoder_layers(model)[layer].self_attn, f"{site}_proj")
            vector = vector.to(device=projection.weight.device, dtype=projection.weight.dtype)
            handles.append(projection.register_forward_hook(lambda _module, _args, output, vector=vector: output + vector))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
