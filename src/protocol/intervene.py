# Per-head hooks: REAL_ICLR's pyvene ITI_Intervener (additive, on the o_proj input or q_proj output) and LoFiT's per-head bias
# on the o_proj input (attn_output = (A+1)*z + v, A=0), and DISCO's push on the q_proj/v_proj output.

from __future__ import annotations

from contextlib import ExitStack, contextmanager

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
def bias_intervention(model, biases: dict[tuple[int, int], torch.Tensor], head_dim: int, site: str = "v"):
    # site "v": on the o_proj input, as LoFiT does, which equals a value push on every token. site "q": on the q_proj output (pre-RoPE).
    if site not in ("q", "v"):
        raise ValueError(f"site must be 'q' or 'v', got {site!r}")
    by_layer: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for (layer, head), v in biases.items():
        by_layer.setdefault(layer, []).append((head, v))
    handles = []
    for layer, heads in by_layer.items():
        def pushed(x, heads=heads):
            x = x.clone()
            for head, v in heads:
                s = slice(head * head_dim, (head + 1) * head_dim)
                x[:, :, s] = x[:, :, s] + v
            return x

        if site == "v":
            handles.append(_o_proj(model, layer).register_forward_pre_hook(lambda _m, args, pushed=pushed: (pushed(args[0]), *args[1:])))
        else:
            q_proj = get_decoder_layers(model)[layer].self_attn.q_proj
            handles.append(q_proj.register_forward_hook(lambda _m, _args, output, pushed=pushed: pushed(output)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def push_intervention(model, biases: dict[str, dict[tuple[int, int], torch.Tensor]], head_dim: int):
    # {"q" and/or "v": {(layer, head): push}}, every position.
    with ExitStack() as stack:
        for site, by_head in biases.items():
            stack.enter_context(bias_intervention(model, by_head, head_dim, site))
        yield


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
