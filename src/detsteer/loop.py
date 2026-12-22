# Interventions that read the model while it runs: the closed loop that switches LoFiT's biases per generated token from a Q/V probe,
# and the extra loss that trains the biases to lower the question probe's hallucination score.

from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F

from src._vendor.qkv_hooks import get_decoder_layers
from src.detector.fields import question_item
from src.protocol.intervene import bias_intervention

SITES = ("q", "v")


def _read_hooks(model, reads: dict, last_only: bool):
    n_heads = model.config.num_attention_heads

    def hook(_module, _args, output, key):
        x = output[:, -1] if last_only else output
        reads[key] = x.float().unflatten(-1, (n_heads, -1)).mean(-1)

    layers = get_decoder_layers(model)
    return [getattr(block.self_attn, f"{site}_proj").register_forward_hook(partial(hook, key=(site, l)))
            for site in SITES for l, block in enumerate(layers)]


def _stack(reads: dict, num_layers: int) -> torch.Tensor:
    # (batch, site, layer, head), the order the detector's fields are flattened in.
    return torch.stack([torch.stack([reads[site, l] for l in range(num_layers)], 1) for site in SITES], 1)


@contextmanager
def closed_loop(model, biases: dict, head_dim: int, probe: tuple, start_on: bool, skip: int, stats: dict):
    # Forward 1 reads the prompt; the next `skip` forwards read the "\nA:" the model writes first. From then on the running mean of the
    # generated tokens' Q/V goes through the answer probe after every forward, and the biases are on for the next token iff it says hallucinated.
    mean, scale, coef, intercept = probe
    num_layers = model.config.num_hidden_layers
    state = {"on": start_on, "calls": 0, "sum": None, "count": 0, "on_steps": 0}
    reads: dict = {}
    by_layer: dict = {}
    for (layer, head), v in biases.items():
        by_layer.setdefault(layer, []).append((head, v))

    def bias_hook(_module, args, heads):
        if not state["on"]:
            return None
        x = args[0].clone()
        for head, v in heads:
            x[:, :, head * head_dim : (head + 1) * head_dim] += v
        return (x, *args[1:])

    def end_hook(_module, _args, _output):
        state["calls"] += 1
        state["on_steps"] += state["on"]
        if state["calls"] > 1 + skip:
            x = _stack(reads, num_layers)[0].flatten()
            state["sum"] = x if state["sum"] is None else state["sum"] + x
            state["count"] += 1
            state["on"] = bool((((state["sum"] / state["count"]) - mean) / scale) @ coef + intercept >= 0)
        reads.clear()

    layers = get_decoder_layers(model)
    handles = _read_hooks(model, reads, last_only=True)
    handles += [layers[l].self_attn.o_proj.register_forward_pre_hook(partial(bias_hook, heads=hs)) for l, hs in by_layer.items()]
    handles.append(model.base_model.norm.register_forward_hook(end_hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
        stats["questions"] = stats.get("questions", 0) + 1
        stats["started_on"] = stats.get("started_on", 0) + int(start_on)
        stats["forwards"] = stats.get("forwards", 0) + state["calls"]
        stats["steered_forwards"] = stats.get("steered_forwards", 0) + state["on_steps"]


def detector_loss(model, tokenizer, questions: list[str], probe: tuple, head_dim: int, weight: float, micro: int):
    # extra(idx, biases) for train_lofit_biases: softplus of the question probe's logit (BCE towards "not hallucinated") at the last token of
    # the protocol prompt, read with the biases on; backpropagated in micro-batches, scaled to a mean over the step's pairs.
    mean, scale, coef, intercept = probe
    num_layers = model.config.num_hidden_layers
    device = next(model.parameters()).device
    log = {"steps": 0, "loss": 0.0}

    def extra(idx, biases):
        texts = [question_item(questions[i]).text for i in idx]
        side, tokenizer.padding_side = tokenizer.padding_side, "right"
        total = 0.0
        try:
            for start in range(0, len(texts), micro):
                enc = tokenizer(texts[start : start + micro], return_tensors="pt", padding=True)
                last = enc.attention_mask.sum(1) - 1
                reads: dict = {}
                handles = _read_hooks(model, reads, last_only=False)
                try:
                    with bias_intervention(model, biases, head_dim):
                        model.base_model(enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device), use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                rows, pos = torch.arange(len(last), device=device), last.to(device)
                x = _stack({k: v[rows, pos] for k, v in reads.items()}, num_layers)
                logits = ((x.flatten(1) - mean) / scale) @ coef + intercept
                loss = weight * F.softplus(logits).sum() / len(idx)
                if loss.requires_grad:  # biases only reach the Q/V of later layers
                    loss.backward()
                total += float(loss)
        finally:
            tokenizer.padding_side = side
        log["steps"] += 1
        log["loss"] += total

    extra.log = log
    return extra
