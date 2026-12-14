# LOCATE as QKV-Lens: one hallucination detector reads the whole (layer, head) field, each cell a head's o_proj input averaged over its
# dims (QKV-Lens's "o" source, one segment per head), here at the answer's last token from the shared feature bank. It trains on the
# fold's train questions (a slice held out for early stopping); heads rank by mean |integrated gradients| over the val answers.

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.logger import get_logger
from src.real_common.per_head import cached_scores
from src.real_common.vqae import compute_metrics

log = get_logger(__name__)


def head_field(features, idxs) -> tuple[np.ndarray, np.ndarray]:
    # (N, L * H) cells and hallucination labels (1 = false answer, as QKV-Lens labels them).
    field = np.concatenate([features.separated_acts[i].astype(np.float32).mean(-1) for i in idxs])
    labels = np.concatenate([features.separated_labels[i] for i in idxs]).astype(np.float32)
    return field.reshape(len(field), -1), 1.0 - labels


class Detector(nn.Module):
    # QKVHalluDetector on one token: FlatMLP projection, then the classifier head; the GELU stands in for the temporal encoder's.
    def __init__(self, in_dim: int, embed_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, embed_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _auroc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return compute_metrics(y.numpy(), model(x).numpy())[1]


def train_detector(x: torch.Tensor, y: torch.Tensor, x_es: torch.Tensor, y_es: torch.Tensor, s, seed: int) -> tuple[Detector, float]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Detector(x.shape[1], s.embed_dim, s.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    # balance_classes: the rarer class is up-weighted to the other's total.
    pos_weight = (y == 0).sum() / (y == 1).sum().clamp(min=1)
    best_state, best_auc, bad = copy.deepcopy(model.state_dict()), -1.0, 0
    for _ in range(s.epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        for start in range(0, len(x), s.batch_size):
            b = perm[start : start + s.batch_size]
            loss = F.binary_cross_entropy_with_logits(model(x[b]), y[b], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        auc = _auroc(model, x_es, y_es)
        if auc > best_auc:
            best_state, best_auc, bad = copy.deepcopy(model.state_dict()), auc, 0
        else:
            bad += 1
            if bad >= s.patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best_auc


def integrated_gradients(model: nn.Module, x: torch.Tensor, steps: int) -> np.ndarray:
    # Per-cell mean |IG| from the all-zeros baseline, which after standardisation is the training mean (QKV-Lens/src/cam.py).
    grads = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        xi = (a * x).requires_grad_(True)
        model(xi).sum().backward()
        grads += xi.grad
    return (x * grads / steps).abs().mean(0).numpy()


def rank_heads(ctx, fold) -> list:
    m, p = ctx.cfg.method, ctx.cfg.protocol

    def compute() -> list:
        f = ctx.features()
        rng = np.random.default_rng(p.seed + fold.index)
        es_q = np.sort(rng.choice(fold.train, size=max(1, int(len(fold.train) * m.val_fraction)), replace=False))
        fit_q = np.setdiff1d(fold.train, es_q)
        x_fit, y_fit = head_field(f, fit_q)
        n_fit = int(len(x_fit) * p.probe_data_fraction)
        x_fit, y_fit = x_fit[:n_fit], y_fit[:n_fit]
        # QKV-Lens's per-channel stats: one mean and std over every cell of the training field.
        mean, std = float(x_fit.mean()), float(x_fit.std()) + 1e-6
        to_t = lambda a: torch.as_tensor((a - mean) / std, dtype=torch.float32)
        x_es, y_es = head_field(f, es_q)
        x_val, y_val = head_field(f, fold.val)
        model, es_auc = train_detector(to_t(x_fit), torch.as_tensor(y_fit), to_t(x_es), torch.as_tensor(y_es), m, p.seed)
        log.info(f"fold {fold.index}: QKV-Lens detector AUROC {es_auc:.3f} early-stopping slice, "
                 f"{_auroc(model, to_t(x_val), torch.as_tensor(y_val)):.3f} val questions")
        scores = integrated_gradients(model, to_t(x_val), m.ig_steps).reshape(ctx.geom.num_layers, ctx.geom.num_heads)
        return [((l, h), float(scores[l, h])) for l in range(ctx.geom.num_layers) for h in range(ctx.geom.num_heads)]

    return cached_scores(ctx, fold, "qkvlens_iti", m.settings(), compute)
