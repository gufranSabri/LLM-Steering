# Per-head hooks: REAL_ICLR's pyvene ITI_Intervener (additive, on the o_proj input or q_proj output) and LoFiT's per-head bias
# on the o_proj input (attn_output = (A+1)*z + v, A=0).

from __future__ import annotations

from contextlib import contextmanager

import torch

from src._vendor.qkv_hooks import get_decoder_layers


def _o_proj(model, layer: int) -> torch.nn.Module:
    return get_decoder_layers(model)[layer].self_attn.o_proj


def _steered(x: torch.Tensor, action: torch.Tensor, generation: bool, state: dict) -> torch.Tensor | None:
    # pyvene forward (no unit_locations) edits every position; pyvene generate skips the prompt call and edits position 0 of each decode step.
    state["calls"] += 1
    if not generation:
        return x + action
    if state["calls"] == 1:
        return None
    x = x.clone()
    x[:, 0:1] = x[:, 0:1] + action
    return x


@contextmanager
def additive_intervention(model, layer_directions: dict[int, torch.Tensor], alpha: float, generation: bool, site: str = "o"):
    # site "o" adds to the o_proj input (per-head attention outputs), "q" to the q_proj output (per-head queries, pre-RoPE).
    if site not in ("o", "q"):
        raise ValueError(f"site must be 'o' or 'q', got {site!r}")
    handles = []
    for layer, direction in layer_directions.items():
        attn = get_decoder_layers(model)[layer].self_attn
        target = attn.o_proj if site == "o" else attn.q_proj
        action = direction.to(device=target.weight.device, dtype=torch.float16) * alpha
        state = {"calls": 0}

        if site == "o":
            def hook(_module, args, action=action, state=state):
                x = _steered(args[0], action, generation, state)
                return None if x is None else (x, *args[1:])

            handles.append(target.register_forward_pre_hook(hook))
        else:
            def hook(_module, _args, output, action=action, state=state):
                return _steered(output, action, generation, state)

            handles.append(target.register_forward_hook(hook))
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
