# Heads read on the model's own answers: every head's output (the o_proj input LoFiT biases) at the answer's last token, a logistic probe
# per head against the judge's verdict, and ITI's mass-mean push along the truthful-minus-hallucinated direction.

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.detector.data import digest
from src.detector.fields import answer_item, span_positions

log = get_logger(__name__)
HEADOUT_VERSION = 1


def _path(cfg, items) -> Path:
    key = digest(cfg.llm.name, HEADOUT_VERSION, [(it.text, it.start, it.length) for it in items])
    return Path(cfg.cache_root) / "detsteer" / f"{cfg.llm.alias}_headout_{key}.pt"


@torch.no_grad()
def _capture(lm, items, batch_size: int) -> torch.Tensor:
    layers = get_decoder_layers(lm.model)
    out = torch.zeros(len(items), len(layers), lm.model.config.hidden_size, dtype=torch.float16)
    order = np.argsort([len(it.text) for it in items], kind="stable")
    where: dict = {}

    def hook(_module, args, layer):
        rows, pos, targets = where["rows"], where["pos"], where["targets"]
        out[targets, layer] = args[0][rows, pos].half().cpu()

    handles = [block.self_attn.o_proj.register_forward_pre_hook(partial(hook, layer=l)) for l, block in enumerate(layers)]
    side, lm.tokenizer.padding_side = lm.tokenizer.padding_side, "right"
    try:
        for start in progress(range(0, len(order), batch_size), desc="head outputs (own answers)", ncols=100):
            batch = order[start : start + batch_size]
            enc = lm.tokenizer([items[i].text for i in batch], return_tensors="pt", padding=True, return_offsets_mapping=True)
            pos = []
            for row, i in enumerate(batch):
                real = int(enc.attention_mask[row].sum())
                pos.append(span_positions(enc.offset_mapping[row, :real].tolist(), items[i])[-1])
            where.update(rows=torch.arange(len(batch), device=lm.device), pos=torch.tensor(pos, device=lm.device), targets=torch.tensor(batch))
            lm.model.base_model(enc.input_ids.to(lm.device), attention_mask=enc.attention_mask.to(lm.device), use_cache=False)
    finally:
        lm.tokenizer.padding_side = side
        for h in handles:
            h.remove()
    return out


def head_outputs(own, lm, answers, batch_size: int) -> torch.Tensor:
    items = [answer_item(own.questions[a.row], a.text) for a in answers]
    path = _path(own.dcfg, items)
    if path.exists():
        log.info(f"head outputs from {path}")
        return torch.load(path)
    acts = _capture(lm, items, batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
    torch.save(acts, tmp)
    tmp.rename(path)
    log.info(f"head outputs: {len(items)} answers saved to {path}")
    return acts


def rank_heads(acts: torch.Tensor, labels: np.ndarray, train: np.ndarray, val: np.ndarray, num_heads: int, head_dim: int, c: float,
               device, chunk: int = 256) -> list[tuple[tuple[int, int], float]]:
    # One L2 logistic regression per head (balanced classes, sklearn's C), fit jointly on the GPU; heads ranked by validation AUROC.
    num_layers = acts.shape[1]
    y = torch.tensor(labels[train], dtype=torch.float32, device=device)
    pos = float(y.mean())
    weight = torch.where(y > 0, 0.5 / pos, 0.5 / (1 - pos))
    keys = [(l, h) for l in range(num_layers) for h in range(num_heads)]
    scores = []
    for start in range(0, len(keys), chunk):
        block = keys[start : start + chunk]
        x = torch.stack([acts[:, l, h * head_dim : (h + 1) * head_dim] for l, h in block], 1).float()
        xt, xv = x[torch.as_tensor(train)].to(device), x[torch.as_tensor(val)].to(device)
        mu, sd = xt.mean(0), xt.std(0) + 1e-6
        xt, xv = (xt - mu) / sd, (xv - mu) / sd
        w = torch.zeros(len(block), head_dim, device=device, requires_grad=True)
        b = torch.zeros(len(block), device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = torch.einsum("nkd,kd->nk", xt, w) + b
            loss = (F.binary_cross_entropy_with_logits(logits, y[:, None].expand_as(logits), reduction="none") * weight[:, None]).mean(0).sum()
            loss = loss + (w ** 2).sum() / (2 * c * len(y))
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val_logits = (torch.einsum("nkd,kd->nk", xv, w) + b).cpu().numpy()
        scores += [roc_auc_score(labels[val], val_logits[:, k]) for k in range(len(block))]
        del xt, xv, w, b
    torch.cuda.empty_cache()
    return sorted(zip(keys, scores), key=lambda kv: -kv[1])


def mass_mean_directions(acts: torch.Tensor, labels: np.ndarray, rows: np.ndarray, heads: list, num_heads: int, head_dim: int) -> dict[int, torch.Tensor]:
    # ITI's center-of-mass push per head: unit (truthful mean - hallucinated mean) times the std of the activations along it.
    directions: dict[int, torch.Tensor] = {}
    y = torch.tensor(labels[rows])
    for layer, head in heads:
        x = acts[torch.as_tensor(rows), layer, head * head_dim : (head + 1) * head_dim].float()
        d = x[y == 0].mean(0) - x[y == 1].mean(0)
        d = d / d.norm()
        directions.setdefault(layer, torch.zeros(num_heads * head_dim))[head * head_dim : (head + 1) * head_dim] = d * (x @ d).std()
    return directions
