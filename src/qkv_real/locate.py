# LOCATE: per slot (one head at one site), PCA to k components fitted on the detector's training answers, then one small QKV-Lens
# detector per slot over the answer's tokens; a slot's score is its detector's AUROC on held-out training questions.
# Also each slot's push: unit mass-mean (true - false) direction times the within-class std of per-token projections onto it.

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.qkv_real.extract import Answers, load_answers, site_dir

log = get_logger(__name__)

CHUNK_BYTES = 2e9


@dataclass
class SlotScores:
    auroc: np.ndarray
    push: np.ndarray


class SlotDetectors(nn.Module):
    # One detector per slot, all slots in one module with no shared weights: per-token Linear -> 2 x Conv1d (kernel 3) ->
    # attention pooling over tokens -> LayerNorm -> logit (the QKV-Lens detector without its BiLSTM).
    def __init__(self, n_slots: int, k: int, hidden: int, dropout: float, generator: torch.Generator):
        super().__init__()

        def uniform(shape, fan_in):
            return nn.Parameter((torch.rand(shape, generator=generator) * 2 - 1) / math.sqrt(fan_in))

        s, d = n_slots, hidden
        self.w_in, self.b_in = uniform((s, k, d), k), uniform((s, d), k)
        self.w_conv = nn.ParameterList([uniform((s, d, d, 3), 3 * d) for _ in range(2)])
        self.b_conv = nn.ParameterList([uniform((s, d), 3 * d) for _ in range(2)])
        self.w_pool = uniform((s, d), d)
        self.ln_w, self.ln_b = nn.Parameter(torch.ones(s, d)), nn.Parameter(torch.zeros(s, d))
        self.w_out, self.b_out = uniform((s, d), d), nn.Parameter(torch.zeros(s))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x (B, T, S, k), mask (B, T) -> logits (B, S)
        b, t, s, _ = x.shape
        keep = mask[:, :, None, None].to(x.dtype)
        h = F.gelu(torch.einsum("btsk,skd->btsd", x, self.w_in) + self.b_in) * keep
        d = h.shape[-1]
        for w, bias in zip(self.w_conv, self.b_conv):
            z = F.conv1d(h.permute(0, 2, 3, 1).reshape(b, s * d, t), w.reshape(s * d, d, 3), bias.reshape(s * d), padding=1, groups=s)
            h = F.gelu(z.reshape(b, s, d, t).permute(0, 3, 1, 2)) * keep
        attn = torch.einsum("btsd,sd->bts", h, self.w_pool).masked_fill(~mask[:, :, None], float("-inf")).softmax(dim=1)
        pooled = F.layer_norm(torch.einsum("bts,btsd->bsd", attn, h), (d,)) * self.ln_w + self.ln_b
        return torch.einsum("bsd,sd->bs", self.dropout(pooled), self.w_out) + self.b_out


def slot_auroc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # scores (N, S), labels (N,) in {0, 1} -> (S,) AUROC per column (Mann-Whitney; continuous scores, so no tie handling).
    ranks = scores.argsort(0).argsort(0).to(torch.float64) + 1
    pos = labels.bool()
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return ((ranks[pos].sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).float()


def fit_pca(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # x (n, S, D) -> per-slot mean (S, D), top-k components (S, D, k), their std (S, k).
    mean = x.mean(0)
    xc = x - mean
    vals, vecs = torch.linalg.eigh(torch.einsum("nsi,nsj->sij", xc, xc) / (len(x) - 1))
    return mean, vecs.flip(-1)[:, :, :k], vals.flip(-1)[:, :k].clamp_min(1e-12).sqrt()


def slot_pushes(v: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # v (N, T, S, D) answers' tokens, mask (N, T), labels (N,) 1 = true -> (S, D) push per slot.
    keep = mask[:, :, None, None].to(v.dtype)
    answer = (v * keep).sum(1) / mask.sum(1).clamp_min(1)[:, None, None].to(v.dtype)
    true = labels.bool()
    diff = answer[true].mean(0) - answer[~true].mean(0)
    unit = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    proj = torch.einsum("ntsd,sd->nts", v, unit)
    ss, count = torch.zeros(v.shape[2], dtype=v.dtype, device=v.device), 0
    for cls in (true, ~true):
        p, m = proj[cls], mask[cls]
        mean = (p * m[:, :, None]).sum((0, 1)) / m.sum()
        ss = ss + (((p - mean) ** 2) * m[:, :, None]).sum((0, 1))
        count += int(m.sum())
    return unit * (ss / (count - 2)).sqrt()[:, None]


@torch.no_grad()
def predict(model: SlotDetectors, z: torch.Tensor, mask: torch.Tensor, batch_size: int) -> torch.Tensor:
    model.eval()
    return torch.cat([model(z[i : i + batch_size], mask[i : i + batch_size]) for i in range(0, len(z), batch_size)])


def train_detectors(z: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor, train_rows: torch.Tensor, stop_rows: torch.Tensor,
                    m, seed: int) -> SlotDetectors:
    # Early stopping per slot on the AUROC of stop_rows: each slot keeps its own best epoch's weights.
    torch.manual_seed(seed)
    model = SlotDetectors(z.shape[2], z.shape[3], m.hidden, m.dropout, torch.Generator().manual_seed(seed)).to(z.device)
    opt = torch.optim.AdamW(model.parameters(), lr=m.lr, weight_decay=m.weight_decay)
    y = labels.float()
    pos_weight = (y[train_rows] == 0).sum() / (y[train_rows] == 1).sum().clamp_min(1)
    best = [p.detach().clone() for p in model.parameters()]
    best_auc = torch.full((z.shape[2],), -1.0, device=z.device)
    stale = torch.zeros(z.shape[2], dtype=torch.long, device=z.device)
    order = torch.Generator().manual_seed(seed + 1)
    for _ in range(m.max_epochs):
        model.train()
        perm = train_rows[torch.randperm(len(train_rows), generator=order).to(train_rows.device)]
        for i in range(0, len(perm), m.batch_size):
            rows = perm[i : i + m.batch_size]
            logits = model(z[rows], mask[rows])
            loss = F.binary_cross_entropy_with_logits(logits, y[rows, None].expand_as(logits), pos_weight=pos_weight, reduction="none")
            opt.zero_grad(set_to_none=True)
            loss.mean(0).sum().backward()
            opt.step()
        auc = slot_auroc(predict(model, z[stop_rows], mask[stop_rows], 512), labels[stop_rows])
        better = auc > best_auc
        for p, bp in zip(model.parameters(), best):
            bp[better] = p.detach()[better]
        best_auc = torch.where(better, auc, best_auc)
        stale = torch.where(better, torch.zeros_like(stale), stale + 1)
        if bool((stale >= m.patience).all()):
            break
    with torch.no_grad():
        for p, bp in zip(model.parameters(), best):
            p.copy_(bp)
    return model


def _layer_tokens(answers: Answers, layer: int, rows: np.ndarray, tokens: str, t_max: int, heads: int) -> torch.Tensor:
    # (N, T, H, D/H) for the answers in `rows`, zero-padded to t_max tokens.
    if tokens == "last":
        return torch.from_numpy(np.asarray(answers.last[layer][rows], dtype=np.float32)).reshape(len(rows), 1, heads, -1)
    n = answers.n_tokens[rows]
    flat_rows = np.concatenate([np.arange(o, o + c) for o, c in zip(answers.offsets[rows], n)])
    flat = torch.from_numpy(np.asarray(answers.tokens[layer][flat_rows], dtype=np.float32))
    flat = torch.cat([flat, torch.zeros(1, flat.shape[1])])
    pos = torch.arange(t_max)[None, :]
    starts = torch.from_numpy(np.concatenate([[0], np.cumsum(n)[:-1]]))[:, None]
    index = torch.where(pos < torch.from_numpy(n)[:, None], starts + pos, len(flat) - 1)
    return flat[index].reshape(len(rows), t_max, heads, -1)


def slot_scores(answers: Answers, detector_qs: np.ndarray, score_qs: np.ndarray, m, seed: int, heads: int,
                device: torch.device) -> SlotScores:
    detector = np.isin(answers.question_idx, detector_qs)
    score = np.isin(answers.question_idx, score_qs)
    rows = np.flatnonzero(detector | score)
    stop_qs = np.random.default_rng(seed).permutation(np.unique(detector_qs))[: max(1, round(len(np.unique(detector_qs)) * m.early_stop_ratio))]
    in_rows = lambda keep: torch.from_numpy(np.flatnonzero(keep[rows])).to(device)
    stop = in_rows(np.isin(answers.question_idx, stop_qs) & detector)
    train = in_rows(detector & ~np.isin(answers.question_idx, stop_qs))
    held = in_rows(score)
    labels = torch.from_numpy(answers.labels[rows]).to(device)
    t_max = 1 if m.tokens == "last" else int(answers.n_tokens[rows].max())
    mask = (torch.arange(t_max)[None, :] < torch.from_numpy(answers.n_tokens[rows] if m.tokens == "all" else np.ones(len(rows), dtype=np.int64))[:, None]).to(device)
    n_layers, width = answers.last.shape[0], answers.last.shape[2]
    if m.k > width // heads:
        raise ValueError(f"qkv_real.k={m.k} exceeds the head dimension {width // heads}")
    per_layer = len(rows) * t_max * width * 4 * 3
    step = max(1, min(n_layers, int(CHUNK_BYTES // per_layer)))
    auroc, push = np.zeros((n_layers, heads), dtype=np.float32), np.zeros((n_layers, heads, width // heads), dtype=np.float32)
    for first in progress(range(0, n_layers, step), desc=f"qkv_real: detectors ({m.tokens} tokens, k={m.k})", ncols=100):
        layers = range(first, min(n_layers, first + step))
        v = torch.cat([_layer_tokens(answers, l, rows, m.tokens, t_max, heads) for l in layers], dim=2).to(device)
        detector_tokens = v[in_rows(detector)][mask[in_rows(detector)]]
        mean, comps, scale = fit_pca(detector_tokens, m.k)
        del detector_tokens
        z = torch.einsum("ntsd,sdk->ntsk", v - mean, comps) / scale * mask[:, :, None, None]
        model = train_detectors(z, mask, labels, train, stop, m, seed + first)
        auroc[layers.start : layers.stop] = slot_auroc(predict(model, z[held], mask[held], 512), labels[held]).reshape(len(layers), heads).cpu().numpy()
        push[layers.start : layers.stop] = slot_pushes(v, mask, labels).reshape(len(layers), heads, -1).cpu().numpy()
        del v, z, model
    return SlotScores(auroc, push)


def score_split(train_qs: np.ndarray, score_ratio: float, seed: int, data_fraction: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    # The fold's train-split questions -> (detector questions, head-scoring questions); probe_data_fraction thins the detector side only.
    perm = np.random.default_rng(seed).permutation(np.sort(train_qs))
    n_score = max(1, round(len(perm) * score_ratio))
    detector = perm[n_score:]
    return np.sort(detector[: max(1, int(len(detector) * data_fraction))]), np.sort(perm[:n_score])


def fold_slot_scores(alias: str, site: str, train_qs: np.ndarray, m, seed: int, data_fraction: float, heads: int, cache_dir: Path) -> SlotScores:
    detector_qs, score_qs = score_split(train_qs, m.score_ratio, seed, data_fraction)
    root = site_dir(alias, m.prompt, site)
    payload = json.dumps({
        "alias": alias, "site": site, "prompt": m.prompt, "tokens": m.tokens, "k": m.k, "seed": seed,
        "detector_qs": detector_qs.tolist(), "score_qs": score_qs.tolist(), "data": (root / "index.npz").stat().st_mtime_ns,
        **{key: getattr(m, key) for key in ("early_stop_ratio", "hidden", "dropout", "lr", "weight_decay", "batch_size", "max_epochs", "patience")},
    }, sort_keys=True)
    path = cache_dir / f"slot_scores_{alias}_{m.prompt}_{site}_{m.tokens}_k{m.k}_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.npz"
    if path.exists():
        data = np.load(path)
        return SlotScores(data["auroc"], data["push"])
    log.info(f"qkv_real: scoring {site} slots on {len(detector_qs)} detector / {len(score_qs)} scoring questions")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = slot_scores(load_answers(alias, m.prompt, site), detector_qs, score_qs, m, seed, heads, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, auroc=scores.auroc, push=scores.push)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores


def select_slots(scores: dict[str, SlotScores], m, fold_index: int, seed: int, runs_root: Path) -> list[tuple[str, int, int]]:
    if m.selection == "detector":
        ranked = sorted(((float(s.auroc[l, h]), site, l, h) for site, s in scores.items() for l, h in np.ndindex(s.auroc.shape)), reverse=True)
        return [(site, int(l), int(h)) for _, site, l, h in ranked[: m.num_heads]]
    (site,) = scores
    if m.selection == "random":
        lo, hi = m.layer_range()
        pool = [(l, h) for l in range(lo, min(hi + 1, scores[site].auroc.shape[0])) for h in range(scores[site].auroc.shape[1])]
        picks = np.random.default_rng(seed + fold_index).choice(len(pool), size=m.num_heads, replace=False)
        return [(site, *pool[i]) for i in sorted(picks)]
    heads = json.loads((runs_root / m.selection_run / "metrics.json").read_text())["folds"][fold_index]["heads"]
    return [(site, int(h[-2]), int(h[-1])) for h in heads[: m.num_heads]]
