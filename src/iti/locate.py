# LOCATE as REAL_ICLR utils.py train_probes/get_top_heads: per-head logistic probe, ranked by validation accuracy.

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src._vendor.progress import progress


def train_probes(seed: int, train_idxs, val_idxs, separated_acts: list, separated_labels: list,
                 num_layers: int, num_heads: int, probe_data_fraction: float) -> np.ndarray:
    # The release keeps the first 50% of train and val rows (likely left over from Table 6); probe_data_fraction=1.0 keeps all.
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


def get_top_heads(seed: int, train_idxs, val_idxs, separated_acts: list, separated_labels: list, num_layers: int,
                  num_heads: int, k: int, probe_data_fraction: float) -> list[tuple[int, int]]:
    accs = train_probes(seed, train_idxs, val_idxs, separated_acts, separated_labels, num_layers, num_heads, probe_data_fraction)
    top = np.argsort(accs.reshape(num_heads * num_layers))[::-1][:k]
    return [(int(i // num_heads), int(i % num_heads)) for i in top]
