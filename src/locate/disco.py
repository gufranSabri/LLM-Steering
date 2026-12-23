# As DISCO's head_stats: heads ranked by nearest-class-mean accuracy on validation answers, separately for the queries and the values.

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.common import Head, Ranking
from src.protocol.data import load_hf, mc2_rows
from src.protocol.features import ActivationBatch
from src.protocol.model import temporary_lm

log = get_logger(__name__)

# Bump when the rows, the capture or the averages change.
STATS_VERSION = 1


@dataclass
class Settings:
    method: str = "disco"
    num_heads: int | None = None

    def validate(self) -> None:
        pass


@dataclass
class SiteStats:
    diff: np.ndarray
    accuracy: np.ndarray


def rank_heads(accuracy: np.ndarray) -> list[tuple[Head, float]]:
    # Ties go head first, then layer, as pandas' stack().nlargest() breaks them in DISCO's code.
    num_layers = accuracy.shape[0]
    order = np.argsort(-accuracy.T.ravel(), kind="stable")
    return [((int(i % num_layers), int(i // num_layers)), float(accuracy.T.ravel()[i] / accuracy.max())) for i in order]


def site_stats(batch: ActivationBatch, train_idxs: np.ndarray, val_idxs: np.ndarray) -> SiteStats:
    train, val = np.isin(batch.question_idx, train_idxs), np.isin(batch.question_idx, val_idxs)
    mean_true = batch.head_wise[train & (batch.labels == 1)].mean(axis=0, dtype=np.float64)
    mean_false = batch.head_wise[train & (batch.labels == 0)].mean(axis=0, dtype=np.float64)
    diff = mean_true - mean_false

    val_true, val_false = batch.head_wise[val & (batch.labels == 1)], batch.head_wise[val & (batch.labels == 0)]
    n = min(len(val_true), len(val_false))
    midpoint = ((mean_true + mean_false) / 2 * diff).sum(-1)

    def called_true(acts: np.ndarray) -> np.ndarray:
        # Nearer to the true mean than to the false one, for every head at once.
        return np.einsum("nlhd,lhd->nlh", acts[:n].astype(np.float64), diff) >= midpoint

    accuracy = (called_true(val_true).sum(0) + (~called_true(val_false)).sum(0)) / (2 * n)
    return SiteStats(diff, accuracy)


@torch.no_grad()
def capture_sites(lm, rows) -> dict[str, ActivationBatch]:
    # Last-token q_proj and v_proj outputs, before RoPE.
    layers, head_dim = get_decoder_layers(lm.model), read_geometry(lm.model).head_dim
    captured: dict = {}

    def make_hook(site: str, layer: int):
        def hook(_module, _args, output):
            captured[site, layer] = output[0, -1]
        return hook

    handles = [getattr(block.self_attn, f"{site}_proj").register_forward_hook(make_hook(site, l)) for site in "qv" for l, block in enumerate(layers)]
    banks: dict[str, np.ndarray] = {}
    try:
        for i, row in enumerate(progress(rows, desc="features (tqa_mc2, q and v)", ncols=100)):
            lm.model(lm.tokenizer(row.prompt, return_tensors="pt").input_ids.to(lm.device))
            for site in "qv":
                acts = torch.stack([captured[site, l] for l in range(len(layers))]).unflatten(-1, (-1, head_dim)).half().cpu().numpy()
                if site not in banks:
                    banks[site] = np.empty((len(rows), *acts.shape), dtype=np.float16)
                banks[site][i] = acts
    finally:
        for h in handles:
            h.remove()
    question_idx = np.array([r.question_idx for r in rows], dtype=np.int64)
    labels = np.array([r.label for r in rows], dtype=np.int64)
    return {site: ActivationBatch(banks[site], question_idx, labels) for site in "qv"}


def fold_stats(ctx) -> list[dict[str, SiteStats]]:
    # Only the averages and grades are cached; the raw q and v banks would take 3 GB.
    payload = json.dumps([ctx.cfg.llm.name, [[f.train.tolist(), f.val.tolist()] for f in ctx.folds], STATS_VERSION])
    path = ctx.cache_root / "disco" / f"{ctx.cfg.llm.alias}_stats_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.npz"
    if not path.exists():
        log.info("capturing q_proj and v_proj outputs")
        with temporary_lm(ctx.cfg.llm.name, torch.float16) as lm:
            banks = capture_sites(lm, mc2_rows(load_hf("multiple_choice")))
        arrays = {}
        for site in "qv":
            for fold in ctx.folds:
                stats = site_stats(banks[site], fold.train, fold.val)
                arrays[f"{site}_{fold.index}_diff"], arrays[f"{site}_{fold.index}_accuracy"] = stats.diff.astype(np.float32), stats.accuracy
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
    data = np.load(path)
    return [{site: SiteStats(data[f"{site}_{f.index}_diff"], data[f"{site}_{f.index}_accuracy"]) for site in "qv"} for f in ctx.folds]


def locate(ctx, _settings) -> list[Ranking]:
    return [{site: rank_heads(stats.accuracy) for site, stats in by_site.items()} for by_site in fold_stats(ctx)]
