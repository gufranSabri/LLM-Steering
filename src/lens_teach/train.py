# Trains the push so that the model's own preferences over the candidate answers match the teacher's.

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.detector.fields import answer_item, span_positions
from src.lens_teach.push import Pushes, pushed
from src.lens_teach.teacher import Lists

log = get_logger(__name__)


def tokenized(tokenizer, question: str, text: str) -> tuple[list[int], int]:
    # The evaluation's prompt, the answer and a newline, which is how the model ends its answers; returns the ids and where the answer starts.
    item = answer_item(question, text)
    enc = tokenizer(item.text, return_offsets_mapping=True)
    newline = tokenizer("a\n", add_special_tokens=False).input_ids[-1]
    return enc.input_ids + [newline], span_positions(enc.offset_mapping, item)[0]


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


def list_loss(gains: torch.Tensor, lists: list, beta: float) -> torch.Tensor:
    # gains: how much the push raised each answer's log-probability. Cross-entropy from the teacher's preferences to the model's, minus the teacher's entropy.
    total = gains.new_zeros(())
    for index, target in lists:
        t = gains.new_tensor(target)
        total = total - (t * (beta * gains[index]).log_softmax(0)).sum() + torch.xlogy(t, t).sum()
    return total / len(lists)


def train_push(lm, heads: list[tuple[int, int]], head_dim: int, questions: list[str], data: list[Lists], m, seed: int) -> tuple[Pushes, list[float]]:
    model, device = lm.model, lm.device
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    pushes = {site: {h: nn.Parameter(m.sigma * torch.randn(head_dim, device=device)) for h in sorted(heads)} for site in m.sites}
    params = [v for by_head in pushes.values() for v in by_head.values()]
    seqs = [[tokenized(lm.tokenizer, questions[d.row], t) for t in d.texts] for d in data]
    pad_id, size = lm.tokenizer.pad_token_id, m.micro_batch_size

    @torch.no_grad()
    def scored(flat):
        return torch.cat([answer_logps(model, pad_id, flat[i : i + size], device) for i in range(0, len(flat), size)])

    counts = [len(s) for s in seqs]
    reference = scored([s for group in seqs for s in group]).split(counts)
    steps = math.ceil(len(data) / m.batch_size) * m.epochs
    optimizer = torch.optim.AdamW(params, lr=m.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (steps - step) / steps))
    losses = []
    for epoch in progress(range(m.epochs), desc="lens_teach: training the push", ncols=100):
        order, total = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed + epoch)).tolist(), 0.0
        for start in range(0, len(order), m.batch_size):
            idx = order[start : start + m.batch_size]
            flat = [s for i in idx for s in seqs[i]]
            with pushed(model, pushes):
                # The loss needs every answer of a question at once, so its gradient is taken at the log-probabilities first, then backpropagated in parts.
                logps = scored(flat).requires_grad_(True)
                loss = sum(list_loss(now - reference[i], data[i].lists, m.beta) for i, now in zip(idx, logps.split([counts[i] for i in idx]))) / len(idx)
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
