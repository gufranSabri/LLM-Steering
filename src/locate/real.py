# As REAL's OneForAll.py get_top_heads_vq (train and save) and utils.py get_vq_top_heads (load and rank).

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src._vendor.logger import get_logger
from src.common import Head, Ranking, require
from src.locate.vqae import TrainingConfig, train_adaptors_parallel_by_layer

log = get_logger(__name__)

RELEASED_DIR = Path(__file__).resolve().parent / "released_head_sorted"
_RELEASE_SETTINGS = {"epochs_vq": 20, "epochs_gru": 10, "batch_size": 32, "c_loss_scale": 1e-3, "lr_vq": 1e-3, "lr_gru": 1e-3, "data_p": 1.0}


@dataclass
class Settings:
    method: str = "real"
    num_heads: int | None = None
    released: bool = True
    codebook: int = 32
    units: int = 8
    per_ratio: float = 0.0
    epochs_vq: int = 20
    epochs_gru: int = 10
    batch_size: int = 32
    c_loss_scale: float = 1e-3
    lr_vq: float = 1e-3
    lr_gru: float = 1e-3
    num_workers: int = 8

    def validate(self) -> None:
        for name in ("codebook", "units", "epochs_vq", "epochs_gru", "batch_size", "num_workers"):
            require(getattr(self, name) >= 1, f"locate.{name} must be >= 1")


def ranking_stem(model_name: str, fold: int, seed: int, s: Settings, data_p: float) -> str:
    # The official name only encodes codebook, units and per_ratio; any other non-release setting gets a hash suffix so caches never collide.
    stem = f"Model_{model_name}_fold_{fold}_seed_{seed}_top_heads_layer_total_codebook_{s.codebook}_units_{s.units}_pratio_{s.per_ratio}"
    settings = {k: getattr(s, k) for k in _RELEASE_SETTINGS if k != "data_p"} | {"data_p": data_p}
    if settings != _RELEASE_SETTINGS:
        stem += "_cfg" + hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return stem


def load_scores(folder: Path, stem: str) -> list:
    pattern = re.compile(rf"^{re.escape(stem)}_\d+\.npy$")
    scores = []
    for path in sorted(folder.glob(f"{stem}_*.npy")):
        if pattern.match(path.name):
            scores.extend(np.load(path, allow_pickle=True))
    return scores


def head_scores(ctx, fold, s: Settings) -> list:
    p, llm, g = ctx.cfg.protocol, ctx.cfg.llm, ctx.geom
    folder = RELEASED_DIR if s.released else ctx.cache_root / "real_head_sorted"
    model_name = (s.released and llm.released_heads) or llm.name.split("/")[-1]
    stem = ranking_stem(model_name, fold.index, p.seed, s, p.probe_data_fraction)
    scores = load_scores(folder, stem)
    if scores:
        log.info(f"fold {fold.index}: loaded {len(scores)} REAL head scores from {folder}/{stem}_*.npy")
        return scores
    if s.released:
        raise FileNotFoundError(f"no released ranking matches {stem}; set locate.released=false to train one")

    log.info(f"fold {fold.index}: training REAL rankings for {g.num_layers * g.num_heads} heads")
    f = ctx.features()
    usable_idxs = np.concatenate([fold.train, fold.val], axis=0)
    labels = np.concatenate([f.separated_labels[i] for i in usable_idxs], axis=0)
    training_cfg = TrainingConfig(
        classifiers_per_gpu=s.num_workers, epochs=s.epochs_vq, lr_vq=s.lr_vq, batch_size_vq=s.batch_size,
        num_embeddings=s.codebook, n_features=s.units, head_dim=g.head_dim, c_loss_scale=s.c_loss_scale,
        lr_gru=s.lr_gru, batch_size_gru=s.batch_size, num_epochs_gru=s.epochs_gru, min_pplx_ratio=s.per_ratio,
        patience=30, data_p=p.probe_data_fraction, seed=p.seed, strict_determinism=True,
    )

    def layer_jobs():
        for layer in range(g.num_layers):
            yield layer, np.ascontiguousarray(np.concatenate([f.separated_acts[i][:, layer, :, :] for i in usable_idxs], axis=0))

    scores = train_adaptors_parallel_by_layer(layer_jobs(), g.num_layers, labels, training_cfg)
    if len(scores) != g.num_layers * g.num_heads:
        raise RuntimeError(f"expected {g.num_layers * g.num_heads} head scores, got {len(scores)}")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{stem}_{len(scores)}.npy", np.array(scores, dtype=object))
    return load_scores(folder, stem)


def rank_heads(scores: list) -> list[tuple[Head, float]]:
    ranked = sorted((item for item in scores if item[1] != 0), key=lambda x: x[1], reverse=True)
    return [((int(layer), int(head)), float(score) / float(ranked[0][1])) for (layer, head), score in ranked]


def locate(ctx, settings: Settings) -> list[Ranking]:
    return [{"o": rank_heads(head_scores(ctx, fold, settings))} for fold in ctx.folds]
