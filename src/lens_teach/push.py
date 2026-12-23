# The push on the chosen heads' queries and values, and decoding it against its own negative.

from __future__ import annotations

import math
from contextlib import contextmanager

import torch

from src._vendor.qkv_hooks import get_decoder_layers

# {"q" and/or "v": {(layer, head): vector}}
Pushes = dict


@contextmanager
def pushed(model, pushes: Pushes, signs: tuple = (1.0,)):
    # Every position. v is added to the head's output, which equals a push on every value. With two signs, even rows get +push and odd rows -push.
    num_heads = model.config.num_attention_heads
    layers = get_decoder_layers(model)
    by_layer: dict = {}
    for site, by_head in pushes.items():
        for (layer, head), v in by_head.items():
            by_layer.setdefault((site, layer), []).append((head, v))

    def add(x, heads):
        index = torch.tensor([h for h, _ in heads], device=x.device)
        delta = x.new_zeros(num_heads, x.shape[-1] // num_heads).index_put((index,), torch.stack([v for _, v in heads]).to(x)).flatten()
        return x + x.new_tensor(signs).repeat(x.shape[0] // len(signs))[:, None, None] * delta

    handles = []
    for (site, layer), heads in by_layer.items():
        attn = layers[layer].self_attn
        if site == "v":
            handles.append(attn.o_proj.register_forward_pre_hook(lambda _m, args, heads=heads: (add(args[0], heads), *args[1:])))
        else:
            handles.append(attn.q_proj.register_forward_hook(lambda _m, _args, out, heads=heads: add(out, heads)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def two_sided(model, pushes: Pushes, gamma: float, cutoff: float, generation: bool):
    # Each row runs twice, with +push and -push, and the caller sees one row of (1 + gamma) log p(+) - gamma log p(-).
    if gamma == 0:
        with pushed(model, pushes):
            yield
        return

    def double(_module, args, kwargs):
        twice = lambda x: x.repeat_interleave(2, 0) if torch.is_tensor(x) else x  # noqa: E731
        kwargs = {k: twice(v) if k in ("input_ids", "attention_mask", "position_ids") else v for k, v in kwargs.items()}
        return tuple(twice(a) if i == 0 else a for i, a in enumerate(args)), kwargs

    def combine(_module, _args, out):
        logp = out.logits.float().log_softmax(-1)
        plus, minus = logp[0::2], logp[1::2]
        scores = (1 + gamma) * plus - gamma * minus
        if generation:
            scores = scores.masked_fill(plus < plus.max(-1, keepdim=True).values + math.log(cutoff), float("-inf"))
        out.logits = scores
        return out

    handles = [model.register_forward_pre_hook(double, with_kwargs=True), model.register_forward_hook(combine)]
    try:
        with pushed(model, pushes, (1.0, -1.0)):
            yield
    finally:
        for h in handles:
            h.remove()
