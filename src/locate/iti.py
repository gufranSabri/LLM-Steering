# As REAL_ICLR utils.py train_probes/get_top_heads: a logistic probe per head, ranked by validation accuracy.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src._vendor.progress import progress
from src.common import Head, Ranking


@dataclass
class Settings:
    method: str = "iti"
    num_heads: int | None = None

    def validate(self) -> None:
        pass


def train_probes(seed: int, train_idxs, val_idxs, separated_acts: list, separated_labels: list,
                 num_layers: int, num_heads: int, probe_data_fraction: float) -> np.ndarray:
    # REAL's release keeps only the first 50% of the rows; probe_data_fraction=1.0 keeps all.
    X_train_all = np.concatenate([separated_acts[i] for i in train_idxs], axis=0)
    X_val_all = np.concatenate([separated_acts[i] for i in val_idxs], axis=0)
    y_train = np.concatenate([separated_labels[i] for i in train_idxs], axis=0)
    y_val = np.concatenate([separated_labels[i] for i in val_idxs], axis=0)
    n_train = int(len(X_train_all) * probe_data_fraction)
    n_val = int(len(X_val_all) * probe_data_fraction)

    accs = []
    for layer in progress(range(num_layers), desc="iti: train_probes", ncols=100):
        for head in range(num_heads):
            clf = LogisticRegression(random_state=seed, max_iter=1000).fit(X_train_all[:n_train, layer, head, :], y_train[:n_train])
            accs.append(accuracy_score(y_val[:n_val], clf.predict(X_val_all[:n_val, layer, head, :])))
    return np.array(accs)


def rank_heads(accs: np.ndarray, num_heads: int) -> list[tuple[Head, float]]:
    return [((int(i // num_heads), int(i % num_heads)), float(accs[i] / accs.max())) for i in np.argsort(accs)[::-1]]


def locate(ctx, _settings) -> list[Ranking]:
    p, g, f = ctx.cfg.protocol, ctx.geom, ctx.features()
    return [
        {"o": rank_heads(train_probes(p.seed, fold.train, fold.val, f.separated_acts, f.separated_labels, g.num_layers, g.num_heads, p.probe_data_fraction), g.num_heads)}
        for fold in ctx.folds
    ]
