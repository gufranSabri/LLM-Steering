# Two stages, both on LoFiT's pairs and loss: learn which pushes stay on, then train those from scratch exactly as LoFiT does.

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.progress import progress
from src.lofit.dpo_bias import LABEL_PAD, _batch_logps, _concatenated_batch
from src.phased.push import phased


def margins(model, pairs: list[dict], pad_id: int, push: torch.Tensor, mask: torch.Tensor, m) -> torch.Tensor:
    ids, attention, labels = _concatenated_batch(pairs, pad_id, push.device)
    # Position t predicts token t + 1, so the last opening token is predicted at start + opening_tokens - 2.
    switch = (labels != LABEL_PAD).int().argmax(1) + m.opening_tokens - 1
    with phased(model, push, mask, m.sites, switch):
        logps = _batch_logps(model, ids, attention, labels)
    return logps[: len(pairs)] - logps[len(pairs) :]


def all_margins(model, data, pad_id, push, mask, m) -> torch.Tensor:
    size = m.bias_batch_size
    with torch.no_grad():
        return torch.cat([margins(model, data[i : i + size], pad_id, push, mask, m).float() for i in range(0, len(data), size)])


def dpo_loss(now: torch.Tensor, reference: torch.Tensor, beta: float) -> torch.Tensor:
    return -F.logsigmoid(beta * (now - reference)).mean()


def batches(n: int, size: int, epochs: int, seed: int) -> list[list[int]]:
    orders = [torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).tolist() for epoch in range(epochs)]
    return [order[i : i + size] for order in orders for i in range(0, n, size)]


def per_epoch(losses: list[float], epochs: int) -> list[float]:
    size = len(losses) // epochs
    return [sum(losses[i : i + size]) / size for i in range(0, len(losses), size)]


def strongest(score: torch.Tensor, count: int) -> torch.Tensor:
    mask = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    mask[score.flatten().topk(count).indices] = True
    return mask.view(score.shape)


def still_on(progress_made: float, total: int, budget: int) -> int:
    # Every push starts on; the count falls along a cubic to the budget at 3/4 of the search.
    return budget + round((total - budget) * (1 - min(1.0, progress_made / 0.75)) ** 3)


def learn_mask(model, data: list[dict], pad_id: int, shape: tuple, budget: int, m, seed: int) -> tuple[torch.Tensor, list[float]]:
    # Movement pruning: a push scores -<gradient, push>, summed over the steps, which estimates how much the loss falls because it is on. Pushes that are off still score, so they can return.
    device = next(model.parameters()).device
    push = nn.Parameter(torch.zeros(shape, device=device))
    score = torch.zeros(shape[:-1], device=device)
    everything = torch.ones_like(score, dtype=torch.bool)
    if budget > score.numel():
        raise ValueError(f"asked for {budget} pushes but there are only {score.numel()}")
    reference = all_margins(model, data, pad_id, push, torch.zeros_like(everything), m)
    optimizer = torch.optim.AdamW([push], lr=m.bias_lr, weight_decay=0.0)
    steps, losses = batches(len(data), m.bias_batch_size, m.mask_epochs, seed), []
    for step, idx in enumerate(progress(steps, desc="phased: learning the mask", ncols=100)):
        count = still_on(step / len(steps), score.numel(), budget)
        on = strongest(score, count)[..., None]
        used = (push.detach() * on).requires_grad_(True)
        loss = dpo_loss(margins(model, [data[i] for i in idx], pad_id, used, everything, m), reference[idx], m.dpo_beta)
        grad, = torch.autograd.grad(loss, used)
        score -= (grad * push.detach()).sum(-1)
        push.grad = grad * on
        nn.utils.clip_grad_norm_([push], 1.0)
        # Adam moves every coordinate by about lr, so this keeps the total step the same size while many pushes are on.
        optimizer.param_groups[0]["lr"] = m.bias_lr * math.sqrt(budget / count)
        optimizer.step()
        losses.append(loss.item())
    return strongest(score, budget), per_epoch(losses, m.mask_epochs)


def train_push(model, data: list[dict], pad_id: int, mask: torch.Tensor, head_dim: int, m, seed: int) -> tuple[torch.Tensor, list[float]]:
    device = next(model.parameters()).device
    mask = mask.to(device)
    units = mask.nonzero()
    torch.manual_seed(seed)
    vectors = nn.Parameter(torch.stack([nn.init.normal_(torch.zeros(head_dim, device=device), std=m.sigma_v) for _ in units]))

    def push():
        return torch.zeros(*mask.shape, head_dim, device=device).index_put(tuple(units.T), vectors)

    reference = all_margins(model, data, pad_id, push(), mask, m)
    optimizer = torch.optim.AdamW([vectors], lr=m.bias_lr, weight_decay=0.0)
    steps, losses = batches(len(data), m.bias_batch_size, m.bias_epochs, seed), []
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (len(steps) - step) / len(steps)))
    for idx in progress(steps, desc="phased: training the pushes", ncols=100):
        loss = dpo_loss(margins(model, [data[i] for i in idx], pad_id, push(), mask, m), reference[idx], m.dpo_beta)
        loss.backward()
        nn.utils.clip_grad_norm_([vectors], 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return push().detach(), per_epoch(losses, m.bias_epochs)
