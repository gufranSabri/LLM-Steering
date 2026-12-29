# One push instead of five copies: it starts as the 1x version (all pushes added) and is trained until the model's word probabilities match the
# summed score of the five copies. Using it costs the same as the 1x version. The five copies' states come from a recording made by student.py.

from __future__ import annotations

import math
from dataclasses import dataclass
from os.path import commonprefix

import torch
from torch import nn

from src._vendor.progress import progress
from src.common import Pushes
from src.steer.mixture import add_up, copies
from src.steer.student import States, Words, _all_logp, _copy_of, _kl, word_error

Text = tuple[list[int], int]  # token ids, and the first position that counts


@dataclass
class Settings:
    epochs: int = 8
    lr: float = 0.01
    batch_size: int = 32  # texts per step
    micro_batch_size: int = 32  # texts per backward pass, for memory only
    word_weight: float = 0.0  # as in student.py


class Targets:
    # The five copies' word probabilities for one text, from their recorded final states.
    def __init__(self, head, states: States, seqs: list[Text], weights: list[float], plain: int):
        self.head, self.states, self.weights, self.plain, self.rows = head, states, weights, plain, {}
        at = 0
        for i in sorted(range(len(seqs)), key=lambda i: len(seqs[i][0])):  # the order in which record() writes them
            n = len(seqs[i][0]) - seqs[i][1]
            self.rows[i] = slice(at, at + n)
            at += n
        assert at == len(states)

    @torch.no_grad()
    def __call__(self, i: int, device) -> torch.Tensor:
        final, _, pushed, _ = self.states.part(self.rows[i], device)
        return add_up(_all_logp(self.head, final.float(), pushed.float(), self.plain), self.weights, -2).log_softmax(-1)


def word_logps(lm, seqs: list[Text], prefix: list[int]) -> torch.Tensor:
    # [tokens that count, vocabulary], text after text. The shared start is run once; gradients pass through it too.
    device, n = lm.device, len(prefix)
    cache = lm.model.base_model(torch.tensor([prefix], device=device), use_cache=True).past_key_values
    length = max(len(ids) for ids, _ in seqs)
    ids = torch.tensor([ids + [lm.tokenizer.pad_token_id] * (length - len(ids)) for ids, _ in seqs], device=device)
    place = torch.arange(length, device=device)[None]
    mask = place < torch.tensor([[len(ids)] for ids, _ in seqs], device=device)
    keep = (mask & (place >= torch.tensor([[start] for _, start in seqs], device=device)))[:, n:]
    final = lm.model.base_model(ids[:, n:], attention_mask=mask.long(), past_key_values=_copy_of(cache, len(seqs)), use_cache=True).last_hidden_state[keep]
    return lm.model.lm_head(final).float().log_softmax(-1)


def _next(seqs: list[Text], device) -> torch.Tensor:
    return torch.cat([Words([text]).words for text in seqs]).to(device)


def _prefix(seqs: list[Text]) -> list[int]:
    return commonprefix([ids for ids, _ in seqs])[: min(start for _, start in seqs)]


@torch.no_grad()
def distance(lm, pushes: Pushes, seqs: list[Text], targets: Targets, size: int) -> dict[str, float]:
    # Per word: KL to the five copies, how far the next word's log probability is off, and how often the likeliest word is the same.
    order, prefix, kl, word, same, n = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0])), _prefix(seqs), 0.0, 0.0, 0.0, 0
    with copies(lm.model, [pushes]):
        for at in range(0, len(order), size):
            some = order[at : at + size]
            got, wanted = word_logps(lm, [seqs[i] for i in some], prefix), torch.cat([targets(i, lm.device) for i in some])
            word += word_error(wanted, got, _next([seqs[i] for i in some], lm.device)).sum().item()
            kl, same, n = kl + _kl(wanted, got).sum().item(), same + (got.argmax(-1) == wanted.argmax(-1)).sum().item(), n + len(got)
    return {"kl": kl / n, "word": word / n, "same_word": same / n}


def fit(lm, start: Pushes, train: list[tuple[list[Text], Targets]], val: tuple[list[Text], Targets], s: Settings, seed: int, desc: str) -> tuple[Pushes, list[dict]]:
    # train: one or more sets of texts with their targets. A model in half precision trains about as well and fits larger batches.
    for p in lm.model.parameters():
        p.requires_grad_(False)
    pushes = {site: {h: nn.Parameter(v.detach().clone().float()) for h, v in by_head.items()} for site, by_head in start.items()}
    params = [v for by_head in pushes.values() for v in by_head.values()]
    texts = [(seqs[i], targets, i) for seqs, targets in train for i in range(len(seqs))]
    prefix = _prefix([text for text, _, _ in texts])
    frozen = lambda: {site: {h: v.detach().clone() for h, v in by_head.items()} for site, by_head in pushes.items()}
    steps = math.ceil(len(texts) / s.batch_size) * s.epochs
    optimizer = torch.optim.AdamW(params, lr=s.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (steps - step) / steps))
    left = lambda x: x["kl"] + s.word_weight * x["word"]
    history = [distance(lm, frozen(), *val, s.micro_batch_size)]
    best, bar = (left(history[0]), frozen()), iter(progress(range(steps), desc=desc, ncols=100))
    for epoch in range(s.epochs):
        order, total, words = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed + epoch)).tolist(), 0.0, 0
        for at in range(0, len(order), s.batch_size):
            batch = [texts[i] for i in order[at : at + s.batch_size]]
            size = sum(len(ids) - first for (ids, first), _, _ in batch)
            for part in range(0, len(batch), s.micro_batch_size):
                some = batch[part : part + s.micro_batch_size]
                with copies(lm.model, [pushes]):
                    got = word_logps(lm, [text for text, _, _ in some], prefix)
                wanted = torch.cat([targets(i, lm.device) for _, targets, i in some])
                loss = _kl(wanted, got)
                if s.word_weight:
                    loss = loss + s.word_weight * word_error(wanted, got, _next([text for text, _, _ in some], lm.device))
                loss = loss.sum() / size
                loss.backward()
                total += loss.item() * size
            words += size
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            next(bar, None)
        history.append({"train": total / words} | distance(lm, frozen(), *val, s.micro_batch_size))
        # The epoch closest to the five copies on the validation questions is kept.
        if left(history[-1]) < best[0]:
            best = left(history[-1]), frozen()
    next(bar, None)
    return best[1], history
