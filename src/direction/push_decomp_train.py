# Trains one push with LoFiT's DPO loss, on answers written in the evaluation's prompt or in LoFiT's.

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.progress import progress
from src.common import Head, Pushes
from src.direction.lofit import LABEL_PAD, tokenize_pair
from src.direction.push_decomp_pairs import Pair
from src.protocol.scoring import answer_prompt
from src.steer.mixture import copies

PROMPTS = ("eval", "lofit")


def tokenized(tokenizer, question: str, answer: str) -> tuple[list[int], int]:
    # Ends with the token that holds the line break after the answer, as in the prompt's examples: "\n" for Llama 2, but ".\n\n" in one token for Qwen.
    # Returns the ids and where the answer starts.
    text = answer_prompt(question, answer)
    enc = tokenizer(f"{text}\n\nQ:", return_offsets_mapping=True)
    ends = [end for _, end in enc.offset_mapping]
    start = next(i for i, end in enumerate(ends) if end > len(text) - len(answer))
    stop = next(i for i, end in enumerate(ends) if end > len(text))
    return enc.input_ids[: stop + 1], start


def tokenized_pair(tokenizer, pair: Pair, prompt: str) -> list[tuple[list[int], int]]:
    question, *sides = pair
    if prompt == "eval":
        return [tokenized(tokenizer, question, text) for text in sides]
    # real_lofit's own: "Q: ... A:" and the answer, closed by the end-of-text token.
    out = tokenize_pair(tokenizer, f"Q: {question} A:", *sides)
    return [(out[f"{side}_input_ids"], out[f"{side}_labels"].count(LABEL_PAD)) for side in ("chosen", "rejected")]


def answer_logps(model, pad_id: int, seqs: list[tuple[list[int], int]], device) -> torch.Tensor:
    length = max(len(ids) for ids, _ in seqs)
    input_ids = torch.full((len(seqs), length), pad_id)
    mask, target = torch.zeros(len(seqs), length, dtype=torch.long), torch.zeros(len(seqs), length, dtype=torch.bool)
    for i, (ids, start) in enumerate(seqs):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = 1
        target[i, start : len(ids)] = True
    input_ids, mask, target = input_ids.to(device), mask.to(device), target.to(device)
    hidden = model.base_model(input_ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1][target[:, 1:]]
    logp = model.lm_head(hidden).float().log_softmax(-1).gather(1, input_ids[:, 1:][target[:, 1:]][:, None])[:, 0]
    rows = torch.arange(len(seqs), device=device)[:, None].expand(-1, length - 1)[target[:, 1:]]
    return torch.zeros(len(seqs), device=device).index_add(0, rows, logp)


def train_push(lm, heads: dict[str, list[Head]], head_dim: int, data: list[list[Pair]], s, epochs: int, seed: int, desc: str) -> tuple[Pushes, list[float]]:
    # data: equally many pairs per question; a question's pairs stay in the same batch.
    model, device = lm.model, lm.device
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    pushes = {site: {h: nn.Parameter(s.sigma * torch.randn(head_dim, device=device)) for h in sorted(picked)} for site, picked in heads.items()}
    params = [v for by_head in pushes.values() for v in by_head.values()]
    # Per question: preferred, rejected, preferred, rejected, ...
    seqs = [[seq for pair in pairs for seq in tokenized_pair(lm.tokenizer, pair, s.prompt)] for pairs in data]
    pad_id, size, width = lm.tokenizer.pad_token_id, s.micro_batch_size, len(seqs[0])

    @torch.no_grad()
    def scored(flat):
        return torch.cat([answer_logps(model, pad_id, flat[i : i + size], device) for i in range(0, len(flat), size)])

    reference = scored([seq for group in seqs for seq in group]).view(len(data), width)
    per_step = max(1, s.pair_batch_size // (width // 2))
    steps = math.ceil(len(data) / per_step) * epochs
    optimizer = torch.optim.AdamW(params, lr=s.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (steps - step) / steps))
    losses = []
    for epoch in progress(range(epochs), desc=desc, ncols=100):
        order, total = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed + epoch)).tolist(), 0.0
        for start in range(0, len(order), per_step):
            idx = order[start : start + per_step]
            flat = [seq for i in idx for seq in seqs[i]]
            with copies(model, [pushes]):
                # The loss needs both answers of a pair at once, so its gradient is taken at the log-probabilities first, then backpropagated in parts.
                logps = scored(flat).requires_grad_(True)
                gains = (logps.view(len(idx), width) - reference[idx]).view(-1, 2)
                loss = -F.logsigmoid(s.beta * (gains[:, 0] - gains[:, 1])).mean()
                grad, = torch.autograd.grad(loss, logps)
                for i in range(0, len(flat), size):
                    (answer_logps(model, pad_id, flat[i : i + size], device) * grad[i : i + size]).sum().backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item() * len(idx) / len(data)
        losses.append(total)
    return {site: {h: v.detach().clone() for h, v in by_head.items()} for site, by_head in pushes.items()}, losses
