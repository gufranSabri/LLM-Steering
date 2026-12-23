# One push per phase of the answer, on any head's queries, keys or values.

from __future__ import annotations

from contextlib import contextmanager

import torch

from src._vendor.qkv_hooks import get_decoder_layers


@contextmanager
def phased(model, push: torch.Tensor, mask: torch.Tensor, sites: str, switch: torch.Tensor):
    # push: (phases, sites, layers, heads, head_dim), mask: the same without head_dim. switch: per row, the first position that takes the last phase's push.
    layers, now = get_decoder_layers(model), {}

    def locate(_module, args, kwargs):
        ids, past = kwargs.get("input_ids", args[0] if args else None), kwargs.get("past_key_values")
        first = past.get_seq_length() if past is not None else 0
        positions = torch.arange(first, first + ids.shape[1], device=ids.device)
        now["phase"] = (positions >= switch.to(ids.device)[:, None]).long().clamp(max=len(push) - 1)

    def add(x, table):
        if x.shape[-1] != table.shape[-1]:
            raise ValueError("this model shares keys between heads, so they cannot be pushed per head")
        return (x + table[now["phase"]]).to(x.dtype)

    handles = [model.base_model.register_forward_pre_hook(locate, with_kwargs=True)]
    for s, layer in mask.any(3).any(0).nonzero().tolist():
        attn, table = layers[layer].self_attn, push[:, s, layer].flatten(1)
        if sites[s] == "v":
            handles.append(attn.o_proj.register_forward_pre_hook(lambda _m, args, table=table: (add(args[0], table), *args[1:])))
        else:
            projection = getattr(attn, f"{sites[s]}_proj")
            handles.append(projection.register_forward_hook(lambda _m, _args, out, table=table: add(out, table)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
