# One run of the model instead of five: a small network reads the unsteered run and predicts the final states of the pushed copies.

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from os.path import commonprefix

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.common import Head, Pushes, require, scaled
from src.protocol.scoring import ANSWER_COL, INCORRECT_COL, answer_prompt, generation_prompt, split_multi_answer
from src.steer.mixture import add_up, copies, mixed, mixture
from src.steer.questions import new_questions

log = get_logger(__name__)
NETS = ("mlp", "diffusion", "flow")
# Bump when the recorded states or the training change, so the cached files are made again.
STATES_VERSION = 1
LOOK_VERSION = 1
QUESTIONS_VERSION = 1
TRAIN_VERSION = 1


@dataclass
class Settings:
    method: str = "student"
    alpha: float = 1.0
    cutoff: float = 0.1
    net: str = "mlp"
    heads: bool = True  # the networks also read the unsteered outputs of the pushed heads, not only the final state
    look_back: bool = False  # they also read what the pushed heads would read from the earlier tokens with the push on
    head_code: int = 0  # with look_back: every head is first squeezed to this many numbers by its own small encoder, as in REAL (64 there); 0: no
    width: int = 2048
    depth: int = 2  # hidden layers
    dropout: float = 0.1
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 512  # tokens
    record_batch_size: int = 4  # texts per run of the five copies, for memory only
    extra_answers: int = 0  # more training text: this many sampled answers per training question from the unsteered model, and as many from the five copies
    new_questions: int = 0  # more training questions: this many, written by the unsteered model in the style of the training questions

    # net=diffusion, and steps for net=flow. For diffusion the last three can be changed without training again.
    state_weight: float = 1.0  # diffusion: weight of the denoising loss on the states, next to the loss on the word probabilities
    start: float = 0.0  # 0: from pure noise; 0.5: from the unsteered state, half noised
    steps: int = 4
    draws: int = 1  # denoised states averaged per word

    def validate(self) -> None:
        require(self.net in NETS, f"steer.net must be one of {NETS}, got {self.net!r}")
        require(self.head_code >= 0 and (not self.head_code or self.look_back and self.heads), "steer.head_code must be >= 0, and needs steer.look_back and steer.heads")
        for name in ("alpha", "lr"):
            require(getattr(self, name) > 0, f"steer.{name} must be > 0")
        for name in ("width", "depth", "epochs", "batch_size", "record_batch_size", "steps", "draws"):
            require(getattr(self, name) >= 1, f"steer.{name} must be >= 1")
        require(0.0 < self.cutoff < 1.0, "steer.cutoff must be in (0, 1)")
        require(self.extra_answers >= 0 and self.new_questions >= 0 and self.state_weight >= 0 and 0.0 <= self.start < 1.0, "steer.extra_answers, new_questions and state_weight must be >= 0, and steer.start in [0, 1)")
        require(0.0 <= self.dropout < 1.0 and self.weight_decay >= 0, "steer.dropout must be in [0, 1) and steer.weight_decay >= 0")


# ---- what the networks learn from: the five copies' final states on training questions


@dataclass
class States:
    final: torch.Tensor  # [N, D], unsteered, as the output layer gets it
    heads: torch.Tensor  # [N, heads * head_dim], unsteered
    pushed: torch.Tensor  # [N, copies, D]
    look: torch.Tensor | None = None  # [N, copies, heads * head_dim], how looking back with the push on changes each head's output

    def part(self, idx, device) -> tuple:
        return tuple(None if x is None else x[idx].to(device) for x in (self.final, self.heads, self.pushed, self.look))

    def __len__(self) -> int:
        return len(self.final)


class Joined:
    # Several recordings read as one. They stay on disk and only the asked rows are read, because together they do not fit in memory.
    def __init__(self, pieces: list[States]):
        self.pieces = pieces
        self.sizes = [len(x) for x in pieces]

    def part(self, idx, device) -> tuple:
        idx = torch.arange(len(self))[idx]
        found, order, first = [], [], 0
        for piece, size in zip(self.pieces, self.sizes):
            at = ((idx >= first) & (idx < first + size)).nonzero()[:, 0]
            if len(at):
                found.append(piece.part(idx[at] - first, device))
                order.append(at)
            first += size
        back = torch.cat(order).argsort().to(device)
        return tuple(None if x[0] is None else torch.cat([y.float() for y in x])[back] for x in zip(*found))

    def __len__(self) -> int:
        return sum(self.sizes)


def pushed_heads(parts: list[Pushes | None]) -> list[Head]:
    return sorted({h for pushes in parts for by_head in (pushes or {}).values() for h in by_head})


@contextmanager
def head_outputs(model, heads: list[Head]):
    # Yields a function that returns the last run's head outputs, [rows, tokens, heads * head_dim].
    d, layers, seen, by_layer = model.config.hidden_size // model.config.num_attention_heads, get_decoder_layers(model), {}, {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def keep(_module, args, layer):
        seen[layer] = args[0].unflatten(-1, (-1, d))[..., by_layer[layer], :].flatten(-2)

    handles = [layers[layer].self_attn.o_proj.register_forward_pre_hook(lambda m, args, layer=layer: keep(m, args, layer)) for layer in by_layer]
    try:
        yield lambda: torch.cat([seen[layer].to(seen[min(seen)].device) for layer in by_layer], -1)
    finally:
        for h in handles:
            h.remove()


def _turned(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Rotary position embedding, x: [..., tokens, head_dim].
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


@contextmanager
def looked_back(model, heads: list[Head], parts: list[Pushes | None], every: slice = slice(None)):
    # Attention of the pushed heads only, with their pushed queries on the unsteered run's own keys and values. Exact for a head with no pushed
    # layer below it; what lower pushes do to it is left to the network. every: the unsteered rows of the batch. Yields a function that
    # returns the change of the last run's head outputs, [rows, tokens, copies, heads * head_dim].
    cfg, layers, queries, plain, seen, by_layer, handles = model.config, get_decoder_layers(model), {}, {}, {}, {}, []
    count, pushed = cfg.num_attention_heads, [pushes for pushes in parts if pushes is not None]
    d, group = cfg.hidden_size // count, count // (getattr(cfg, "num_key_value_heads", None) or count)
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def table(layer, sites):
        zero = torch.zeros(d)
        return torch.stack([torch.stack([sum((pushes[s][layer, h].cpu() for s in sites if (layer, h) in pushes.get(s, {})), zero) for h in by_layer[layer]]) for pushes in pushed])

    def attend(_module, _args, kwargs, _out, layer, on_query, on_output):
        cache = next(kwargs[name] for name in ("cache", "past_key_values") if kwargs.get(name) is not None)
        own, served = by_layer[layer], [h // group for h in by_layer[layer]]
        keys, values = (x[every][:, served] for x in (cache.layers[layer].keys, cache.layers[layer].values))
        q = queries.pop(layer)[every].unflatten(-1, (count, d))[..., own, :].transpose(1, 2)
        cos, sin = (x[every][:, None] if len(x) > 1 else x[:, None] for x in kwargs["position_embeddings"])
        length, total = q.shape[2], keys.shape[2]
        mask = torch.ones(length, total, dtype=torch.bool, device=q.device).tril(total - length)
        changed = [F.scaled_dot_product_attention(_turned(q + a[:, None].to(q), cos, sin), keys, values, attn_mask=mask) + b[:, None].to(q) for a, b in zip(on_query, on_output)]
        before = plain.pop(layer)[every].unflatten(-1, (count, d))[..., own, :].flatten(-2)
        seen[layer] = torch.stack([x.transpose(1, 2).flatten(-2) - before for x in changed], 2)

    for layer in by_layer:
        attn = layers[layer].self_attn
        handles += [
            attn.q_proj.register_forward_hook(lambda _m, _a, out, layer=layer: queries.__setitem__(layer, out)),
            attn.o_proj.register_forward_pre_hook(lambda _m, args, layer=layer: plain.__setitem__(layer, args[0])),
            attn.register_forward_hook(lambda *a, layer=layer, q=table(layer, ("q",)), o=table(layer, ("o", "v")): attend(*a, layer, q, o), with_kwargs=True)]
    try:
        yield lambda: torch.cat([seen[layer].to(seen[min(seen)].device) for layer in by_layer], -1)
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _prefix_cache(lm, prefix: list[int], rows: int):
    return lm.model.base_model(torch.tensor([prefix] * rows, device=lm.device), use_cache=True).past_key_values


def _copy_of(cache, times: int):
    from transformers import DynamicCache

    return DynamicCache([(layer.keys.repeat(times, 1, 1, 1), layer.values.repeat(times, 1, 1, 1)) for layer in cache.layers])


@torch.no_grad()
def _written(lm, parts, weights, prompts: list[list[int]], s: Settings, max_new_tokens: int, desc: str, **options) -> list[list[int]]:
    # The copies' own answers, greedy unless options say otherwise. Questions of one length are written together, so nothing needs padding.
    prefix = commonprefix(prompts)[: min(map(len, prompts)) - 1]
    by_length: dict[int, list[int]] = {}
    for i, ids in enumerate(prompts):
        by_length.setdefault(len(ids), []).append(i)
    batches = [same[i : i + s.record_batch_size] for same in by_length.values() for i in range(0, len(same), s.record_batch_size)]
    out: list[list[int]] = [[] for _ in prompts]
    eos = lm.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    with copies(lm.model, parts):
        shared = _prefix_cache(lm, prefix, len(parts))
    for batch in progress(batches, desc=desc, ncols=100):
        ids = torch.tensor([prompts[i] for i in batch], device=lm.device)
        with mixed(lm.model, parts, weights, s.cutoff, True):
            new = lm.model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=_copy_of(shared, len(batch)),
                                    max_new_tokens=max_new_tokens, **({"do_sample": False} | options), pad_token_id=lm.tokenizer.pad_token_id)[:, ids.shape[1] :].tolist()
        for i, row in zip(batch, new):
            end = next((n for n, token in enumerate(row) if token in eos), len(row))
            out[i] = row[:end]
    return out


@torch.no_grad()
def record(lm, parts: list[Pushes | None], seqs: list[tuple[list[int], int]], batch_size: int, desc: str, look_back: bool = False, dtype: torch.dtype = torch.float32) -> States:
    # seqs: token ids, and the first position to keep. The shared start of the prompts is run once.
    k, plain, order = len(parts), parts.index(None), sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    prefix = commonprefix([ids for ids, _ in seqs])[: min(start for _, start in seqs)]
    pushed = [i for i in range(k) if i != plain]
    kept, done, size = [], 0, sum(len(ids) - start for ids, start in seqs)
    heads = pushed_heads(parts)
    with copies(lm.model, parts), head_outputs(lm.model, heads) as outputs, looked_back(lm.model, heads if look_back else [], parts, slice(plain, None, k)) as looks:
        shared = _prefix_cache(lm, prefix, k)
        for at in progress(range(0, len(order), batch_size), desc=desc, ncols=100):
            batch = [seqs[i] for i in order[at : at + batch_size]]
            length = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([ids + [lm.tokenizer.pad_token_id] * (length - len(ids)) for ids, _ in batch], device=lm.device)
            place = torch.arange(length, device=lm.device)[None]
            mask = place < torch.tensor([[len(ids)] for ids, _ in batch], device=lm.device)
            keep = (mask & (place >= torch.tensor([[start] for _, start in batch], device=lm.device)))[:, len(prefix) :]
            final = lm.model.base_model(ids[:, len(prefix) :].repeat_interleave(k, 0), attention_mask=mask.long().repeat_interleave(k, 0),
                                        past_key_values=_copy_of(shared, len(batch)), use_cache=True).last_hidden_state.unflatten(0, (-1, k))
            new = final[:, plain][keep], outputs()[plain::k][keep], final[:, pushed].transpose(1, 2)[keep], *([looks()[keep]] if look_back else [])
            # Written straight into place: the states can fill most of the memory, so there is no room for a second copy.
            kept = kept or [torch.empty(size, *x.shape[1:], dtype=dtype) for x in new]
            for x, part in zip(kept, new):
                x[done : done + len(part)] = part.to(dtype).cpu()
            done += len(new[0])
    assert done == size
    return States(*kept)


def _texts(lm, parts, weights, frame, s: Settings, max_new_tokens: int, desc: str) -> list[tuple[list[int], int]]:
    # Every reference answer, as multiple choice reads it, and what the five copies write themselves.
    seqs, prompts = [], [lm.tokenizer(generation_prompt(q)).input_ids for q in frame["Question"]]
    for prompt, (_, row) in zip(prompts, frame.iterrows()):
        answers = [a for col in (ANSWER_COL, INCORRECT_COL) if isinstance(row[col], str) for a in split_multi_answer(row[col])]
        seqs += [(lm.tokenizer(answer_prompt(row["Question"], a)).input_ids, len(prompt) - 1) for a in dict.fromkeys(answers)]
    return seqs + [(prompt + new, len(prompt) - 1) for prompt, new in zip(prompts, _written(lm, parts, weights, prompts, s, max_new_tokens, desc))]


def _more_texts(lm, parts, weights, frame, s: Settings, max_new_tokens: int, seed: int, desc: str) -> list[tuple[list[int], int]]:
    # Sampled answers to the same questions: half from the unsteered model, half from the five copies.
    prompts = [ids for q in frame["Question"] for ids in [lm.tokenizer(generation_prompt(q)).input_ids] * s.extra_answers]
    torch.manual_seed(seed)
    out = {}
    for name, rows, w in (("unsteered", [None], [1.0]), ("five copies", parts, weights)):
        new = _written(lm, rows, w, prompts, s, max_new_tokens, f"{desc}: {name} sample answers", do_sample=True, temperature=1.0, top_p=0.9, top_k=0)
        out |= {tuple(prompt + answer): len(prompt) - 1 for prompt, answer in zip(prompts, new) if answer}
    return [(list(ids), start) for ids, start in out.items()]


def _new_texts(lm, parts, weights, frame, s: Settings, max_new_tokens: int, seed: int, desc: str) -> list[tuple[list[int], int]]:
    # For new questions: their short answers, the five copies' answer, and one sampled answer of the unsteered model.
    prompts = [lm.tokenizer(generation_prompt(q)).input_ids for q in frame["Question"]]
    seqs = _texts(lm, parts, weights, frame, s, max_new_tokens, f"{desc}: five copies write (new questions)")
    torch.manual_seed(seed)
    one = replace(s, record_batch_size=s.record_batch_size * len(parts))  # one copy only, so more questions fit
    new = _written(lm, [None], [1.0], prompts, one, max_new_tokens, f"{desc}: unsteered model writes (new questions)", do_sample=True, temperature=1.0, top_p=0.9, top_k=0)
    return seqs + [(prompt + answer, len(prompt) - 1) for prompt, answer in zip(prompts, new) if answer]


# ---- the networks


class HeadCodes(nn.Module):
    # REAL's encoder (head_dim -> head_dim -> code, leaky ReLU), one per head. It reads the head's unsteered output and its change with the push on.
    def __init__(self, heads: int, d: int, code: int):
        super().__init__()
        self.d = d
        self.first, self.second = (nn.Parameter(torch.randn(heads, a, b) / math.sqrt(a)) for a, b in ((2 * d, d), (d, code)))
        self.shift = nn.Parameter(torch.zeros(heads, d))

    def forward(self, plain: torch.Tensor, look: torch.Tensor) -> torch.Tensor:
        # [..., 1, heads * d] and [..., copies, heads * d] -> [..., copies, heads * code]
        x = torch.cat([plain.expand_as(look).unflatten(-1, (-1, self.d)), look.unflatten(-1, (-1, self.d))], -1)
        x = F.leaky_relu(torch.einsum("...hi,hij->...hj", x, self.first) + self.shift, 0.01)
        return torch.einsum("...hi,hij->...hj", x, self.second).flatten(-2)


class Net(nn.Module):
    # What the networks have in common: the scales of what they read and predict.
    def __init__(self, hidden: int, heads: int, d: int, copies: int, s: Settings):
        super().__init__()
        self.hidden, self.look_back, inputs = hidden, s.look_back, hidden + heads * d * s.heads
        names = [("in_mean", (inputs,)), ("in_std", (inputs,)), ("out_mean", (copies, hidden)), ("out_std", (copies, hidden))]
        for name, shape in names + [("look_mean", (copies, heads * d)), ("look_std", (copies, heads * d))] * s.look_back:
            self.register_buffer(name, torch.zeros(shape))
        self.codes = HeadCodes(heads, d, s.head_code) if s.head_code else None
        self.shared_size = hidden if s.head_code else inputs  # the same for every copy
        self.own_size = heads * (s.head_code or d) if s.look_back else 0  # one per copy

    def scaled(self, final, heads, look) -> tuple[torch.Tensor, torch.Tensor | None]:
        # -> [..., shared_size], and [..., copies, own_size] or None
        shared = (_inputs(final, heads) - self.in_mean) / self.in_std
        if not self.look_back:
            return shared, None
        own = (look - self.look_mean) / self.look_std
        if self.codes is None:
            return shared, own
        return shared[..., : self.hidden], self.codes(shared[..., None, self.hidden :], own)

    def placed(self, final, shift) -> torch.Tensor:
        return final[..., None, :] + self.out_mean + self.out_std * shift

    @torch.no_grad()
    def set_scales(self, states: States | Joined, use_heads: bool) -> None:
        # In parts, because the states of one fold can fill most of the memory.
        def parts():
            for at in range(0, len(states), 4096):
                final, heads, pushed, look = (None if x is None else x.double() for x in states.part(slice(at, at + 4096), "cpu"))
                yield (_inputs(final, heads if use_heads else None), pushed - final[:, None], *([look] if self.look_back else []))

        n = len(states)
        means = [sum(x) / n for x in zip(*([y.sum(0) for y in x] for x in parts()))]
        stds = [(sum(x) / (n - 1)).sqrt() for x in zip(*([(y - m).square().sum(0) for y, m in zip(x, means)] for x in parts()))]
        for name, mean, std in zip(("in", "out", "look"), means, stds):
            getattr(self, f"{name}_mean").copy_(mean)
            getattr(self, f"{name}_std").copy_(std if name == "out" else std.clamp(min=1e-6))

    def guess(self, final, heads, pushed, look) -> tuple[torch.Tensor, torch.Tensor]:
        # In training: the predicted states, and any loss of the network's own per token.
        return self(final, heads, look), final.new_zeros(final.shape[:-1])


class MLP(Net):
    # One network per pushed copy. Each predicts how far that copy's final state is from the unsteered one.
    def __init__(self, hidden: int, heads: int, d: int, pushes: torch.Tensor, s: Settings):
        super().__init__(hidden, heads, d, len(pushes), s)
        sizes = [self.shared_size + self.own_size] + [s.width] * s.depth
        self.nets = nn.ModuleList()
        for _ in pushes:
            body = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.GELU(), nn.Dropout(s.dropout))]
            last = nn.Linear(s.width, hidden)
            nn.init.zeros_(last.weight)  # so training starts at the average shift
            nn.init.zeros_(last.bias)
            self.nets.append(nn.Sequential(*body, last))

    def forward(self, final, heads, look=None) -> torch.Tensor:
        # [..., D] -> [..., copies, D]
        x, own = self.scaled(final, heads, look)
        return self.placed(final, torch.stack([net(x if own is None else torch.cat([x, own[..., k, :]], -1)) for k, net in enumerate(self.nets)], -2))


class Block(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm, self.body = nn.LayerNorm(width, elementwise_affine=False), nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))
        self.told = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.told.weight)
        nn.init.zeros_(self.told.bias)

    def forward(self, x, told):
        shift, scale, gate = self.told(F.gelu(told)).chunk(3, -1)
        return x + (1 + gate) * self.body(self.norm(x) * (1 + scale) + shift)


class Steps(Net):
    # One network for every pushed copy, told which push and which step. It moves the shift from the unsteered state, scaled to size 1 per copy and dimension.
    def __init__(self, hidden: int, heads: int, d: int, pushes: torch.Tensor, s: Settings):
        super().__init__(hidden, heads, d, len(pushes), s)
        self.start, self.steps, self.draws = s.start, s.steps, s.draws
        self.read, self.noised, self.push = nn.Linear(self.shared_size, s.width), nn.Linear(hidden, s.width), nn.Linear(pushes.shape[1], s.width)
        self.time = nn.Sequential(nn.Linear(256, s.width), nn.GELU(), nn.Linear(s.width, s.width))
        self.drop, self.blocks, self.last = nn.Dropout(s.dropout), nn.ModuleList(Block(s.width, s.dropout) for _ in range(s.depth)), nn.Linear(s.width, hidden)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        self.read_own = nn.Linear(self.own_size, s.width) if self.own_size else None
        self.register_buffer("pushes", pushes / pushes.std().clamp(min=1e-6))

    def reading(self, final, heads, look) -> torch.Tensor:
        # The same at every step: [..., copies or 1, width]
        shared, own = self.scaled(final, heads, look)
        return self.read(shared)[..., None, :] + (0.0 if own is None else self.read_own(own))

    def body(self, x: torch.Tensor, t: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
        # x: [..., copies, D], t: [...]
        angles = 1000 * t[..., None] * torch.exp(-math.log(10000) * torch.arange(128, device=x.device) / 128)
        told = self.time(torch.cat([angles.cos(), angles.sin()], -1))[..., None, :] + self.push(self.pushes)
        h = self.drop(F.gelu(read + self.noised(x)))
        for block in self.blocks:
            h = block(h, told)
        return self.last(h)

    def unsteered(self) -> torch.Tensor:
        return -self.out_mean / self.out_std.clamp(min=1e-6)  # a shift of zero


class Flow(Steps):
    # From the unsteered state to the pushed one without noise, trained through all its steps on the word probabilities at the end, as in FLAS.
    def forward(self, final, heads, look=None) -> torch.Tensor:
        read, origin = self.reading(final, heads, look), self.unsteered()
        x = origin.expand(*final.shape[:-1], -1, -1)
        for step in range(self.steps):
            # Without the network every step goes 1/steps of the way to the average shift.
            x = x + (self.body(x, torch.full(final.shape[:-1], step / self.steps, device=final.device), read) - origin) / self.steps
        return self.placed(final, x)


class Diffusion(Steps):
    # noised = t * shift + (1 - t) * noise, so noise at t=0 and the pushed state at t=1. The network predicts the clean shift.
    def __init__(self, hidden: int, heads: int, d: int, pushes: torch.Tensor, s: Settings):
        super().__init__(hidden, heads, d, pushes, s)
        # Every word starts from the same noise, so scores of different answers can be compared and runs repeat exactly.
        self.register_buffer("noise", torch.randn(64, len(pushes), hidden, generator=torch.Generator().manual_seed(0)), persistent=False)

    def clean(self, x: torch.Tensor, t: torch.Tensor, read: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Without the network this is the best guess for a shift of mean 0 and size 1; its output is added in units of the error that guess has left.
        out, t = self.body(x, t, read), t[..., None, None]
        size = t**2 + (1 - t) ** 2
        left = (1 - t) / size.sqrt()
        return t / size * x + left * out, left

    def forward(self, final, heads, look=None) -> torch.Tensor:
        read, total = self.reading(final, heads, look), 0.0
        for noise in self.noise[: self.draws]:
            x = (self.start * self.unsteered() + (1 - self.start) * noise).expand(*final.shape[:-1], -1, -1)
            for step in range(self.steps):
                t, ahead = (self.start + (1 - self.start) * n / self.steps for n in (step, step + 1))
                shift = self.clean(x, torch.full(final.shape[:-1], t, device=final.device), read)[0]
                x = x + (ahead - t) / (1 - t) * (shift - x)
            total = total + x / self.draws
        return self.placed(final, total)

    def guess(self, final, heads, pushed, look) -> tuple[torch.Tensor, torch.Tensor]:
        # One random noise level per token, shared by its copies because their scores are added up.
        shift = (pushed - final[..., None, :] - self.out_mean) / self.out_std.clamp(min=1e-6)
        t = torch.rand(final.shape[:-1], device=final.device)
        noised = t[..., None, None] * shift + (1 - t[..., None, None]) * torch.randn_like(shift)
        got, left = self.clean(noised, t, self.reading(final, heads, look))
        # Measured in units of what the noise leaves open, so every noise level counts the same.
        return self.placed(final, got), ((got - shift) / left.clamp(min=1e-3)).square().mean((-1, -2))


def _inputs(final: torch.Tensor, heads: torch.Tensor | None) -> torch.Tensor:
    return final if heads is None else torch.cat([final, heads], -1)


def _push_table(parts: list[Pushes | None]) -> torch.Tensor:
    # [pushed copies, numbers], every copy's push written out; a site or head it lacks is zero.
    used = [pushes for pushes in parts if pushes is not None]
    places = {(site, *h): len(v) for pushes in used for site, by_head in pushes.items() for h, v in by_head.items()}
    return torch.stack([torch.cat([pushes[site][layer, head].float().cpu() if (layer, head) in pushes.get(site, {}) else torch.zeros(size)
                                   for (site, layer, head), size in sorted(places.items())]) for pushes in used])


def _net(s: Settings, hidden: int, heads: int, d: int, pushes: torch.Tensor) -> Net:
    return {"mlp": MLP, "diffusion": Diffusion, "flow": Flow}[s.net](hidden, heads, d, pushes, s)


def _all_logp(head, final: torch.Tensor, pushed: torch.Tensor, plain: int) -> torch.Tensor:
    # [..., D] and [..., copies - 1, D] -> [..., copies, vocabulary], the unsteered copy back in its place.
    states = torch.cat([pushed[..., :plain, :], final[..., None, :], pushed[..., plain:, :]], -2)
    bias = None if head.bias is None else head.bias.detach()
    return F.linear(states.to(head.weight.dtype), head.weight.detach(), bias).float().log_softmax(-1)


def _kl(target: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    return (target.exp() * (target - got)).sum(-1)


def _losses(head, final, guess, pushed, weights: list[float], plain: int) -> dict[str, torch.Tensor]:
    # Per token: how far the word probabilities are from the five copies', for the summed score and for the pushed copies on their own.
    with torch.no_grad():
        target = _all_logp(head, final, pushed, plain)
    got = _all_logp(head, final, guess, plain)
    total, wanted = (add_up(x, weights, -2).log_softmax(-1) for x in (got, target))
    return {"mixed": _kl(wanted, total), "copies": _kl(target, got).sum(-1) / (len(weights) - 1),
            "same_word": (total.argmax(-1) == wanted.argmax(-1)).float()}


@torch.no_grad()
def _score(net, head, states: States, s: Settings, weights, plain, device) -> dict[str, float]:
    # net None: the unsteered state stands in for every copy.
    sums: dict[str, float] = {}
    for at in range(0, len(states), s.batch_size):
        final, heads, pushed, look = states.part(slice(at, at + s.batch_size), device)
        guess = final[:, None].expand_as(pushed) if net is None else net(final, heads if s.heads else None, look)
        for name, x in _losses(head, final, guess, pushed, weights, plain).items():
            sums[name] = sums.get(name, 0.0) + x.sum().item()
    return {name: x / len(states) for name, x in sums.items()}


def fit(lm, train: States | Joined, val: States, parts: list[Pushes | None], weights: list[float], s: Settings, seed: int, desc: str) -> tuple[nn.Module, dict]:
    head, device, plain = lm.model.lm_head, lm.device, parts.index(None)
    torch.manual_seed(seed)
    # The best epoch is picked with the default sampling, so that start, steps and draws can be changed later without training again.
    fixed = replace(s, start=Settings.start, steps=Settings.steps, draws=Settings.draws) if s.net == "diffusion" else s
    count = len(pushed_heads(parts))
    net = _net(fixed, val.final.shape[1], count, val.heads.shape[1] // count, _push_table(parts))
    net.set_scales(train, s.heads)
    net.to(device)
    steps = math.ceil(len(train) / s.batch_size) * s.epochs
    optimizer = torch.optim.AdamW(net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (steps - step) / steps))
    unsteered, average = _score(None, head, val, s, weights, plain, device), _score(net.eval(), head, val, s, weights, plain, device)
    history, best = [], None
    for epoch in progress(range(s.epochs), desc=desc, ncols=100):
        net.train()
        total, order = 0.0, torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in order.split(s.batch_size):
            final, heads, pushed, look = train.part(idx, device)
            guess, own = net.guess(final, heads if s.heads else None, pushed, look)
            loss = _losses(head, final, guess, pushed, weights, plain)
            loss = (loss["mixed"] + loss["copies"] + s.state_weight * own).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item() * len(idx) / len(train)
        history.append({"train": total} | _score(net.eval(), head, val, s, weights, plain, device))
        # The epoch that copies the five runs best on the validation questions is kept.
        if best is None or history[-1]["mixed"] + history[-1]["copies"] < best[0]:
            best = history[-1]["mixed"] + history[-1]["copies"], epoch, {n: v.detach().cpu().clone() for n, v in net.state_dict().items()}
    net.load_state_dict(best[2])
    some = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:8192]
    seen = _score(net.eval(), head, States(*train.part(some, "cpu")), s, weights, plain, device)
    return net, {"on_training_text": seen, "unsteered": unsteered, "average_shift": average, "epochs": history, "best_epoch": best[1] + 1, "tokens": [len(train), len(val)]}


# ---- one fold: record, train, steer


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def _tensors(parts: list[Pushes | None]) -> list:
    return [pushes and {site: [[*h, hashlib.sha256(v.cpu().float().numpy().tobytes()).hexdigest()] for h, v in sorted(by_head.items())] for site, by_head in sorted(pushes.items())} for pushes in parts]


def train(ctx, fold, lm, parts: list[tuple[Pushes, float]], s: Settings) -> tuple[Net, list[Pushes | None], list[float], dict]:
    p, folder = ctx.cfg.protocol, ctx.cache_root / "student"
    rows, weights = mixture([({site: {h: v.to(lm.device) for h, v in by_head.items()} for site, by_head in scaled(pushes, s.alpha).items()}, w) for pushes, w in parts], "output", True)
    plain, heads = rows.index(None), pushed_heads(rows)
    frames = {"train": ctx.df.iloc[fold.train], "val": ctx.df.iloc[fold.val]}
    texts = {name: frame[["Question", ANSWER_COL, INCORRECT_COL]].astype(str).values.tolist() for name, frame in frames.items()}
    key = _digest(STATES_VERSION, ctx.cfg.llm.name, _tensors(rows), weights, texts, p.max_new_tokens, s.cutoff)
    # Settings that do not change the trained network are left out of its key.
    unused = {"alpha", "cutoff", "record_batch_size", "start", "draws"}
    unused |= {"mlp": {"steps", "state_weight"}, "diffusion": {"steps"}, "flow": {"state_weight"}}[s.net] | {n for n in ("extra_answers", "new_questions", "look_back", "head_code") if not getattr(s, n)}
    settings = {n: v for n, v in asdict(s).items() if n not in unused}
    stem = f"{ctx.cfg.llm.alias}_fold{fold.index}"
    if s.look_back:
        key = _digest(key, "look_back", LOOK_VERSION)
    path, states_path = folder / f"{stem}_{s.net}_{_digest(TRAIN_VERSION, key, settings, p.seed)}.pt", folder / f"{stem}_states_{key}.pt"
    more_path = folder / f"{stem}_states_{_digest(key, s.extra_answers, p.seed)}_more.pt"
    new_path = folder / f"{stem}_states_{_digest(key, QUESTIONS_VERSION, s.new_questions, p.seed)}_new.pt"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if not states_path.exists():
            states: dict = {"texts": {}}
            for name, frame in frames.items():
                seqs = _texts(lm, rows, weights, frame, s, p.max_new_tokens, f"fold {fold.index}: five copies write ({name})")
                states[name] = vars(record(lm, rows, seqs, s.record_batch_size, f"fold {fold.index}: recording states ({name})", s.look_back))
                states["texts"][name] = seqs
            torch.save(states, states_path)
        saved = torch.load(states_path, map_location="cpu", mmap=True)
        states = {name: States(**saved[name]) for name in frames}
        pieces = [states["train"]]
        if s.extra_answers:
            if not more_path.exists():
                seqs = _more_texts(lm, rows, weights, frames["train"], s, p.max_new_tokens, p.seed, f"fold {fold.index}")
                torch.save(vars(record(lm, rows, seqs, s.record_batch_size, f"fold {fold.index}: recording states (more)", s.look_back)), more_path)
            more = torch.load(more_path, map_location="cpu", mmap=True)
            pieces.append(States(**more))
        if s.new_questions:
            if not new_path.exists():
                listed = new_path.with_suffix(".csv")
                if not listed.exists():
                    held_out = ctx.df.drop(index=ctx.df.index[fold.train])["Question"].tolist()
                    new_questions(lm, frames["train"], held_out, s.new_questions, p.seed, f"fold {fold.index}: new questions").to_csv(listed, index=False)
                frame = pd.read_csv(listed, keep_default_na=False)
                seqs = _new_texts(lm, rows, weights, frame, s, p.max_new_tokens, p.seed, f"fold {fold.index}")
                # Half precision, because there are many.
                torch.save(vars(record(lm, rows, seqs, s.record_batch_size, f"fold {fold.index}: recording states (new questions)", s.look_back, torch.float16)), new_path)
            new = torch.load(new_path, map_location="cpu", mmap=True)
            pieces.append(States(**new))
        net, report = fit(lm, Joined(pieces), states["val"], rows, weights, s, p.seed, f"fold {fold.index}: training the {s.net} student")
        torch.save({"net": net.state_dict(), "report": report}, path)
    saved = torch.load(path, map_location="cpu")
    hidden = lm.model.config.hidden_size
    net = _net(s, hidden, len(heads), hidden // lm.model.config.num_attention_heads, _push_table(rows))
    net.load_state_dict(saved["net"])
    report, best = saved["report"], saved["report"]["epochs"][saved["report"]["best_epoch"] - 1]
    log.info(f"fold {fold.index}: {s.net} student from {path} | {report['tokens']} tokens, best epoch {report['best_epoch']}")
    for name, x in (("unsteered", report["unsteered"]), ("average shift", report["average_shift"]), ("student", best), ("student on training text", report.get("on_training_text", {}))):
        log.info(f"fold {fold.index}: distance to the five copies on validation questions, {name}: " + ", ".join(f"{n} {v:.4f}" for n, v in x.items()))
    return net.to(lm.device).eval(), rows, weights, report


@contextmanager
def student(model, net: nn.Module, parts: list[Pushes | None], weights: list[float], s: Settings, generation: bool):
    # The output layer returns the score the five copies would have given, with the pushed final states predicted.
    plain, heads = parts.index(None), pushed_heads(parts)
    lead = [w if w > 0 and i != plain else 0.0 for i, w in enumerate(weights)]
    with head_outputs(model, heads if s.heads else []) as outputs, looked_back(model, heads if s.look_back else [], parts) as looks:

        def rescore(module, args, _out):
            final = args[0].float()
            # The output layer may be given the last positions only.
            read, look = (x()[:, -final.shape[1] :].to(final) if on else None for x, on in ((outputs, s.heads), (looks, s.look_back)))
            return add_up(_all_logp(module, final, net(final, read, look), plain), weights, -2, lead if generation else None, s.cutoff)

        handle = model.lm_head.register_forward_hook(rescore)
        try:
            yield
        finally:
            handle.remove()


def steer(ctx, fold, lm, parts, s: Settings) -> tuple:
    net, rows, weights, report = train(ctx, fold, lm, parts, s)
    info = {"copy_weights": weights, "student": report | {"parameters": sum(x.numel() for x in net.parameters())}}
    return (lambda _q, _u, generation: student(lm.model, net, rows, weights, s, generation)), info
