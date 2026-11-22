# LOCATE: train a logistic-regression probe per (layer, head) on the MC2
# activations, rank by validation accuracy, pick the top-K heads. Ported
# from honest_llama/utils.py's train_probes / get_top_heads.
#
# Groups rows by question_idx directly (saved at capture time) instead of
# reloading the HF dataset to re-derive question boundaries via cumsum.
#
# make_locate(...) binds this fold's data and returns locate(llm) -> list[Site],
# the exact signature SteeringLLM.run_fold() calls -- every method's locate.py
# exports a locate() of this same shape, only built differently.

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src.iti.utils.activations import ActivationBatch
from src.wrapper import Site


def flattened_idx_to_layer_head(flat_idx: int, num_heads: int) -> tuple[int, int]:
    return flat_idx // num_heads, flat_idx % num_heads


def layer_head_to_flattened_idx(layer: int, head: int, num_heads: int) -> int:
    return layer * num_heads + head


def head_site(layer: int, head: int, head_dim: int) -> Site:
    return Site(layer=layer, module="o_proj", hook_point="input", start=head * head_dim, stop=(head + 1) * head_dim)


def _rows_for_questions(batch: ActivationBatch, question_idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isin(batch.question_idx, question_idxs)
    return batch.head_wise[mask], batch.labels[mask]


def train_probes(
    seed: int,
    train_question_idxs: np.ndarray,
    val_question_idxs: np.ndarray,
    batch: ActivationBatch,
    num_layers: int,
    num_heads: int,
) -> tuple[list[LogisticRegression], np.ndarray]:
    X_train, y_train = _rows_for_questions(batch, train_question_idxs)
    X_val, y_val = _rows_for_questions(batch, val_question_idxs)

    probes = []
    all_head_accs = []

    for layer in progress(range(num_layers), desc="train_probes", ncols=100):
        for head in range(num_heads):
            clf = LogisticRegression(random_state=seed, max_iter=1000).fit(
                X_train[:, layer, head, :], y_train
            )
            y_val_pred = clf.predict(X_val[:, layer, head, :])
            all_head_accs.append(accuracy_score(y_val, y_val_pred))
            probes.append(clf)

    return probes, np.array(all_head_accs)


def make_locate(
    mc2_batch: ActivationBatch,
    train_question_idxs: np.ndarray,
    val_question_idxs: np.ndarray,
    num_heads_to_select: int,
    seed: int,
):
    # Binds this fold's data and returns locate(llm) -> list[Site], the
    # fixed signature SteeringLLM.run_fold() calls.
    top_heads_holder: list[tuple[int, int]] = []

    def locate(llm) -> list[Site]:
        geom = read_geometry(llm.model)
        probes, all_head_accs = train_probes(
            seed, train_question_idxs, val_question_idxs, mc2_batch, geom.n_layers, geom.n_heads
        )
        top_accs = np.argsort(all_head_accs)[::-1][:num_heads_to_select]
        top_heads = [flattened_idx_to_layer_head(idx, geom.n_heads) for idx in top_accs]
        top_heads_holder[:] = top_heads
        return [head_site(layer, head, geom.head_dim) for layer, head in top_heads]

    locate.top_heads = top_heads_holder  # readable by the caller after locate(llm) runs, for logging
    return locate
