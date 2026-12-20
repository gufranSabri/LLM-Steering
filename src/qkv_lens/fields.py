# Q and V of the unsteered model at every token of an answer, read in the prompt the answer was sampled in.

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.disco.config import SITES
from src.protocol.scoring import answer_prompt

# Character range of a token inside the answer text.
Span = tuple[int, int]


def answer_spans(offsets: list[Span], answer_start: int, answer_length: int) -> tuple[list[int], list[Span]]:
    # Positions of the answer's tokens and their character ranges; a first token that also holds the space before the answer is cut to the answer.
    positions, spans = [], []
    for position, (start, end) in enumerate(offsets):
        if end > answer_start and start < answer_start + answer_length:
            positions.append(position)
            spans.append((max(start - answer_start, 0), min(end - answer_start, answer_length)))
    return positions, spans


@torch.no_grad()
def answer_activations(lm, items: list[tuple[str, str]], batch_size: int, desc: str) -> Iterator[tuple[int, list[Span], dict[str, torch.Tensor]]]:
    # Yields (index in items, spans, {site: (tokens, layer, D)}), shortest texts first, on the model's device.
    layers = get_decoder_layers(lm.model)
    captured: dict = {}

    def make_hook(key):
        def hook(_module, _args, output):
            captured[key] = output
        return hook

    texts = [answer_prompt(q, a) for q, a in items]
    order = np.argsort([len(t) for t in texts], kind="stable")
    side, lm.tokenizer.padding_side = lm.tokenizer.padding_side, "right"
    handles = [getattr(block.self_attn, f"{site}_proj").register_forward_hook(make_hook((site, l))) for site in SITES for l, block in enumerate(layers)]
    try:
        for start in progress(range(0, len(order), batch_size), desc=desc, ncols=100):
            batch = order[start : start + batch_size]
            enc = lm.tokenizer([texts[i] for i in batch], return_tensors="pt", padding=True, return_offsets_mapping=True)
            lm.model.base_model(enc.input_ids.to(lm.device), attention_mask=enc.attention_mask.to(lm.device), use_cache=False)
            for row, i in enumerate(batch):
                answer = items[i][1]
                real = int(enc.attention_mask[row].sum())
                positions, spans = answer_spans(enc.offset_mapping[row, :real].tolist(), len(texts[i]) - len(answer), len(answer))
                first, last = positions[0], positions[-1] + 1
                yield int(i), spans, {site: torch.stack([captured[site, l][row, first:last] for l in range(len(layers))], 1) for site in SITES}
            captured.clear()
    finally:
        lm.tokenizer.padding_side = side
        for h in handles:
            h.remove()
