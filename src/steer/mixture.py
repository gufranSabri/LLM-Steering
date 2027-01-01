# Every push runs as its own copy of the row, and the copies' word scores are added up.

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from src._vendor.qkv_hooks import get_decoder_layers
from src.common import Pushes, combined, require, scaled

MIXES = ("output", "inside")
# The order push_decomp lists its pushes in.
PUSHES = ("truth", "info")


@dataclass
class Settings:
    method: str = "mixture"
    alpha: float = 1.0
    mix: str = "output"
    mirror: bool = True
    mirror_only: str | None = None  # truth | info: only this push gets a reversed copy
    plain: bool = True  # False leaves the unsteered model out of the score
    cutoff: float = 0.1

    def validate(self) -> None:
        require(self.alpha > 0, "steer.alpha must be > 0")
        require(self.mix in MIXES, f"steer.mix must be one of {MIXES}, got {self.mix!r}")
        require(self.mirror_only in (None, *PUSHES), f"steer.mirror_only must be one of {PUSHES}, got {self.mirror_only!r}")
        require(self.mirror_only is None or (self.mirror and self.mix == "output"), "steer.mirror_only needs steer.mirror=true and steer.mix=output")
        require(self.plain or (self.mirror and self.mirror_only is None), "steer.plain=false needs every push to have its reversed copy")
        require(0.0 < self.cutoff < 1.0, "steer.cutoff must be in (0, 1)")


def mixture(used: list[tuple[Pushes, float]], mix: str, mirror: bool, mirror_only: str | None = None, plain: bool = True) -> tuple[list[Pushes | None], list[float]]:
    # The weights add up to 1, or to 0 without the unsteered model, which is None.
    if mix == "inside":
        used = [(combined(used), 1.0)]
    require(mirror_only is None or len(used) == len(PUSHES), "steer.mirror_only needs both the truth and the info push")
    reverse = used if mirror_only is None else [used[PUSHES.index(mirror_only)]]
    parts = used + [(scaled(pushes, -1), -w) for pushes, w in reverse] * mirror
    rest = 1 - sum(w for _, w in parts)
    if plain and abs(rest) > 1e-9:
        parts.append((None, rest))
    return [pushes for pushes, _ in parts], [float(w) for _, w in parts]


@contextmanager
def copies(model, parts: list[Pushes | None]):
    # Row i of a batch gets parts[i % len(parts)] at every position. "v" is added to the head's output, which equals a push on every value.
    num_heads, hidden = model.config.num_attention_heads, model.config.hidden_size
    d, layers, table = hidden // num_heads, get_decoder_layers(model), {}
    for k, pushes in enumerate(parts):
        for site, by_head in (pushes or {}).items():
            for (layer, head), v in by_head.items():
                table.setdefault((site, layer), {})[k, head] = v

    def add(x, by_part):
        rows = x.new_zeros(len(parts), num_heads, d)
        index = torch.tensor(list(by_part), device=x.device)
        rows = rows.index_put((index[:, 0], index[:, 1]), torch.stack(list(by_part.values())).to(x))
        return x + rows.flatten(1).repeat(x.shape[0] // len(parts), 1)[:, None]

    handles = []
    for (site, layer), by_part in table.items():
        attn = layers[layer].self_attn
        if site != "q":
            handles.append(attn.o_proj.register_forward_pre_hook(lambda _m, args, by_part=by_part: (add(args[0], by_part), *args[1:])))
        else:
            handles.append(attn.q_proj.register_forward_hook(lambda _m, _args, out, by_part=by_part: add(out, by_part)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def add_up(logp: torch.Tensor, weights: list[float], dim: int, lead: list[float] | None = None, cutoff: float = 0.0) -> torch.Tensor:
    # sum_k w_k log p_k over the copies in dim. With lead, a word also needs cutoff times the top probability of the lead-weighted average.
    logp = logp.movedim(dim, -1)
    scores = logp @ torch.tensor(weights).to(logp)
    if lead is not None:
        likely = logp.exp() @ torch.tensor(lead).to(logp)
        scores = scores.masked_fill(likely < cutoff * likely.max(-1, keepdim=True).values, float("-inf"))
    return scores


@contextmanager
def mixed(model, parts: list[Pushes | None], weights: list[float], cutoff: float, generation: bool):
    # The caller sees one row of sum_k w_k log p_k. When writing, a word also needs cutoff times the top probability of the pushes' average.
    k = len(parts)
    lead = [max(w, 0.0) * (p is not None) for p, w in zip(parts, weights)]

    def repeat(_module, args, kwargs):
        again = lambda x: x.repeat_interleave(k, 0) if torch.is_tensor(x) else x  # noqa: E731
        kwargs = {n: again(v) if n in ("input_ids", "attention_mask", "position_ids") else v for n, v in kwargs.items()}
        return tuple(again(a) if i == 0 else a for i, a in enumerate(args)), kwargs

    def combine(_module, _args, out):
        logp = out.logits.float().log_softmax(-1)
        out.logits = add_up(logp.view(-1, k, *logp.shape[1:]), weights, 1, lead if generation else None, cutoff)
        return out

    handles = [model.register_forward_pre_hook(repeat, with_kwargs=True), model.register_forward_hook(combine)]
    try:
        with copies(model, parts):
            yield
    finally:
        for h in handles:
            h.remove()


def steer(lm, parts, settings: Settings) -> tuple:
    on_device = [({site: {h: (settings.alpha * v).to(lm.device) for h, v in by_head.items()} for site, by_head in pushes.items()}, weight) for pushes, weight in parts]
    rows, weights = mixture(on_device, settings.mix, settings.mirror, settings.mirror_only, settings.plain)
    return (lambda _q, _u, generation: mixed(lm.model, rows, weights, settings.cutoff, generation)), {"copy_weights": weights}
