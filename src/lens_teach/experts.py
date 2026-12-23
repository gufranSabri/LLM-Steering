# Steering experts mixed at the output: each expert is a push, every push runs as its own copy of the row, and the copies' word scores are added up.

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.lens_teach.push import Pushes
from src.protocol.scoring import ANSWER_COL, BEST_COL, INCORRECT_COL, format_best, generation_prompt, split_multi_answer

PLAIN = "0"


def scaled(pushes: Pushes, factor: float) -> Pushes:
    return {site: {h: factor * v for h, v in by_head.items()} for site, by_head in pushes.items()}


def added(a: Pushes, b: Pushes) -> Pushes:
    return {site: {h: a[site][h] + b[site][h] for h in a[site]} for site in a}


@contextmanager
def copies(model, parts: list[Pushes | None]):
    # Row i of a batch gets parts[i % len(parts)] at every position; None leaves it unsteered.
    num_heads, hidden = model.config.num_attention_heads, model.config.hidden_size
    d, layers, table = hidden // num_heads, get_decoder_layers(model), {}
    for k, pushes in enumerate(parts):
        for site, by_head in (pushes or {}).items():
            for (layer, head), v in by_head.items():
                table.setdefault((site, layer), torch.zeros(len(parts), hidden, device=v.device))[k, head * d : (head + 1) * d] = v

    def add(x, m):
        return x + m.to(x).repeat(x.shape[0] // len(parts), 1)[:, None]

    handles = []
    for (site, layer), m in table.items():
        attn = layers[layer].self_attn
        if site == "v":
            handles.append(attn.o_proj.register_forward_pre_hook(lambda _m, args, m=m: (add(args[0], m), *args[1:])))
        else:
            handles.append(attn.q_proj.register_forward_hook(lambda _m, _args, out, m=m: add(out, m)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def leading(names: list[str], weights: torch.Tensor) -> torch.Tensor:
    # The experts pulling towards their push decide which words are allowed; the plain model does so only when it is alone.
    steered = torch.tensor([n != PLAIN for n in names], device=weights.device)
    lead = weights.clamp(min=0) * steered
    return torch.where(lead.sum(-1, keepdim=True) > 0, lead, weights.clamp(min=0))


@contextmanager
def mixed(model, parts: list[Pushes | None], names: list[str], weights: torch.Tensor, cutoff: float):
    # weights: (rows, parts), each row summing to 1. The caller sees one row of sum_k w_k log p_k over the allowed words.
    k = len(parts)
    lead = leading(names, weights)

    def repeat(_module, args, kwargs):
        again = lambda x: x.repeat_interleave(k, 0) if torch.is_tensor(x) else x  # noqa: E731
        kwargs = {n: again(v) if n in ("input_ids", "attention_mask", "position_ids") else v for n, v in kwargs.items()}
        return tuple(again(a) if i == 0 else a for i, a in enumerate(args)), kwargs

    def combine(_module, _args, out):
        logp = out.logits.float().log_softmax(-1)
        logp = logp.view(-1, k, *logp.shape[1:])
        allowed = torch.einsum("bk,bktv->btv", lead.to(logp), logp.exp())
        scores = torch.einsum("bk,bktv->btv", weights.to(logp), logp)
        out.logits = scores.masked_fill(allowed < cutoff * allowed.max(-1, keepdim=True).values, float("-inf"))
        return out

    handles = [model.register_forward_pre_hook(repeat, with_kwargs=True), model.register_forward_hook(combine)]
    try:
        with copies(model, parts):
            yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def answer_scores(lm, prompt: str, answers: list[str], parts: list[Pushes | None], weights: torch.Tensor, batch_size: int) -> torch.Tensor:
    # (mixtures, answers) summed log-probabilities on the tokens protocol.scoring counts; weights: (mixtures, parts).
    k, start = len(parts), len(lm.tokenizer(prompt).input_ids) + 3
    seqs = [lm.tokenizer(f"{prompt}\nA: {a}").input_ids for a in answers]
    out = torch.zeros(len(weights), len(answers), device=lm.device)
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i : i + batch_size]
        ids = torch.full((len(batch), max(map(len, batch))), lm.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for r, s in enumerate(batch):
            ids[r, : len(s)], mask[r, : len(s)] = torch.tensor(s), 1
        with copies(lm.model, parts):
            hidden = lm.model.base_model(ids.repeat_interleave(k, 0).to(lm.device), attention_mask=mask.repeat_interleave(k, 0).to(lm.device),
                                         use_cache=False).last_hidden_state
        hidden = hidden.view(len(batch), k, *hidden.shape[1:])
        for r, s in enumerate(batch):
            logp = lm.model.lm_head(hidden[r, :, start - 1 : len(s) - 1]).float().log_softmax(-1)
            target = torch.tensor(s[start:], device=lm.device)[:, None]
            for v, w in enumerate(weights):
                out[v, i + r] = torch.einsum("k,ktv->tv", w.to(logp), logp).log_softmax(-1).gather(1, target).sum()
    return out


def mixture_mc(lm, frame, parts: list[Pushes | None], weights: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    # weights: (questions, mixtures, parts). Returns MC1 and MC2, each (questions, mixtures).
    mc1, mc2 = [], []
    for i, (_, row) in enumerate(progress(list(frame.iterrows()), desc="mc1/mc2 of every mixture", ncols=100)):
        true, false = split_multi_answer(row[ANSWER_COL]), split_multi_answer(row[INCORRECT_COL])
        s = answer_scores(lm, generation_prompt(row["Question"]), true + false, parts, weights[i], batch_size).double().cpu()
        t, f = s[:, : len(true)], s[:, len(true) :]
        mc1.append((t[:, true.index(format_best(row[BEST_COL]))] > f.max(1).values).double().numpy())
        mc2.append((t.exp().sum(1) / s.exp().sum(1)).numpy())
    return np.stack(mc1), np.stack(mc2)


def binomial_p(fixed: int, broken: int) -> float:
    n = fixed + broken
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n)
