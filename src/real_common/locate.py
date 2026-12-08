# REAL head ranking: OneForAll.py's get_top_heads_vq (train + save) and utils.py's get_vq_top_heads (load + top-k + normalize_by_max).

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from src._vendor.logger import get_logger
from src.real_common.vqae import TrainingConfig, train_adaptors_parallel_by_layer

log = get_logger(__name__)

RELEASED_DIR = Path(__file__).resolve().parent / "released_head_sorted"
_RELEASE_SETTINGS = {"epochs_vq": 20, "epochs_gru": 10, "batch_size": 32, "c_loss_scale": 1e-3, "lr_vq": 1e-3, "lr_gru": 1e-3, "data_p": 1.0}


def ranking_stem(model_name: str, fold: int, seed: int, rcfg, data_p: float) -> str:
    # The official name only encodes codebook/units/per_ratio; any other non-release setting gets a hash suffix so caches never collide.
    stem = f"Model_{model_name}_fold_{fold}_seed_{seed}_top_heads_layer_total_codebook_{rcfg.codebook}_units_{rcfg.units}_pratio_{rcfg.per_ratio}"
    settings = {k: getattr(rcfg, k) for k in _RELEASE_SETTINGS if k != "data_p"} | {"data_p": data_p}
    if settings != _RELEASE_SETTINGS:
        stem += "_cfg" + hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return stem


def load_rankings(head_sorted_dir: Path, stem: str) -> list:
    pattern = re.compile(rf"^{re.escape(stem)}_\d+\.npy$")
    results = []
    for path in sorted(head_sorted_dir.glob(f"{stem}_*.npy")):
        if pattern.match(path.name):
            results.extend(np.load(path, allow_pickle=True))
    return results


def ensure_rankings(ctx, fold, rcfg) -> list:
    p = ctx.cfg.protocol
    head_sorted_dir = Path(rcfg.head_sorted_dir) if rcfg.head_sorted_dir else ctx.cache_root / "real_head_sorted"
    model_name = rcfg.ranking_model_name or ctx.cfg.llm.name.split("/")[-1]
    stem = ranking_stem(model_name, fold.index, p.seed, rcfg, p.probe_data_fraction)
    results = load_rankings(head_sorted_dir, stem)
    if results:
        log.info(f"fold {fold.index}: loaded {len(results)} REAL head scores from {head_sorted_dir}/{stem}_*.npy")
        return results
    if head_sorted_dir.resolve() == RELEASED_DIR:
        raise FileNotFoundError(f"no released ranking matches {stem}; the released files only cover the release settings")

    log.info(f"fold {fold.index}: training REAL rankings for {ctx.geom.num_layers * ctx.geom.num_heads} heads")
    f = ctx.features()
    usable_idxs = np.concatenate([fold.train, fold.val], axis=0)
    labels = np.concatenate([f.separated_labels[i] for i in usable_idxs], axis=0)
    training_cfg = TrainingConfig(
        classifiers_per_gpu=rcfg.num_workers, epochs=rcfg.epochs_vq, lr_vq=rcfg.lr_vq, batch_size_vq=rcfg.batch_size,
        num_embeddings=rcfg.codebook, n_features=rcfg.units, head_dim=ctx.geom.head_dim, c_loss_scale=rcfg.c_loss_scale,
        lr_gru=rcfg.lr_gru, batch_size_gru=rcfg.batch_size, num_epochs_gru=rcfg.epochs_gru, min_pplx_ratio=rcfg.per_ratio,
        patience=30, data_p=p.probe_data_fraction, seed=p.seed, strict_determinism=True,
    )

    def layer_jobs():
        for layer in range(ctx.geom.num_layers):
            yield layer, np.ascontiguousarray(np.concatenate([f.separated_acts[i][:, layer, :, :] for i in usable_idxs], axis=0))

    results = train_adaptors_parallel_by_layer(layer_jobs(), ctx.geom.num_layers, labels, training_cfg)
    if len(results) != ctx.geom.num_layers * ctx.geom.num_heads:
        raise RuntimeError(f"expected {ctx.geom.num_layers * ctx.geom.num_heads} head scores, got {len(results)}")
    head_sorted_dir.mkdir(parents=True, exist_ok=True)
    np.save(head_sorted_dir / f"{stem}_{len(results)}.npy", np.array(results, dtype=object))
    return load_rankings(head_sorted_dir, stem)


def get_vq_top_heads(results: list, k: int) -> list[tuple[tuple[int, int], float]]:
    non_zero = [item for item in results if item[1] != 0]
    ranked = sorted(non_zero, key=lambda x: x[1], reverse=True)[:k]
    max_value = max(item[1] for item in ranked)
    return [((int(item[0][0]), int(item[0][1])), float(item[1]) / float(max_value)) for item in ranked]
