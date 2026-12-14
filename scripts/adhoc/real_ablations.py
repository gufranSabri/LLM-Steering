# Isolation ablations on REAL's per-head scorer (o_proj site), CPU only; each variant's top-48 vs REAL's and ITI's steered heads.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model_ctx import CACHE, FEATURES, ITI_RUN, REAL_RUN, mc1, real_scores, save_report
from src._vendor.progress import progress
from src.protocol.data import fold_split, separate_by_question
from src.real_common.vqae import SimVQForLLM, compute_metrics, mix_seed, set_global_determinism, train_and_evaluate_prior, train_one_block

OUT_DIR = CACHE / "real_ablation"
N_Q, SEED, VAL_RATIO, NUM_FOLD, TOP_K = 817, 42, 0.2, 2, 48
UNITS, CODEBOOK = 8, 32
CPU = torch.device("cpu")

ROWS = (
    ("REAL", f"REAL as steered ({mc1('real_iti')})"),
    ("ITI", f"ITI probe accuracy ({mc1('iti')})"),
    ("random", "random 48 heads (expected)"),
    ("R0", "REAL rerun on CPU (noise floor)"),
    ("A", "A: no contrastive loss"),
    ("B", "B: REAL codes + logreg, no GRU"),
    ("C", "C: untrained VQ codes + GRU"),
    ("D", "D: raw act + logreg, REAL split"),
)


def _real_split(n_pos: int, n_neg: int, rng_seed: int):
    # train_and_evaluate_prior's split (vqae.py:221-237), so B and D are scored on the GRU's own held-out rows.
    gen = torch.Generator(device="cpu")
    gen.manual_seed((rng_seed + 101) % (2**31 - 1))
    pos_perm = torch.randperm(n_pos, generator=gen).numpy()
    neg_perm = torch.randperm(n_neg, generator=gen).numpy()
    n_tr_pos = max(1, min(int(0.8 * n_pos), n_pos - 1))
    n_tr_neg = max(1, min(int(0.8 * n_neg), n_neg - 1))
    n_eval = min(n_pos - n_tr_pos, n_neg - n_tr_neg)
    return pos_perm[:n_tr_pos], pos_perm[n_tr_pos:][:n_eval], neg_perm[:n_tr_neg], neg_perm[n_tr_neg:][:n_eval]


def _logreg_auc(pos_feats: np.ndarray, neg_feats: np.ndarray, split, seed: int) -> float:
    ptr, pte, ntr, nte = split
    X_tr = np.concatenate([pos_feats[ptr], neg_feats[ntr]])
    X_te = np.concatenate([pos_feats[pte], neg_feats[nte]])
    y_tr = np.r_[np.ones(len(ptr)), np.zeros(len(ntr))]
    y_te = np.r_[np.ones(len(pte)), np.zeros(len(nte))]
    clf = LogisticRegression(random_state=seed, max_iter=1000).fit(X_tr, y_tr)
    return float(compute_metrics(y_te, clf.decision_function(X_te))[1])


def _codes(vq, x, pos, neg):
    vq.eval()
    with torch.inference_mode():
        return vq(x[pos])[4].view(-1, UNITS, CODEBOOK), vq(x[neg])[4].view(-1, UNITS, CODEBOOK)


def score_head(layer: int, head: int, acts: np.ndarray, labels: np.ndarray, role: np.ndarray, seed: int):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t0 = time.time()
    job_seed = mix_seed(seed, layer, head)
    out = {}

    # ITI exactly as src/iti/locate.py: fp16 rows, fit on the train questions, accuracy on the val questions.
    tr, va = role == 0, role == 1
    probe = LogisticRegression(random_state=seed, max_iter=1000).fit(acts[tr], labels[tr])
    out["ITI"] = float(accuracy_score(labels[va], probe.predict(acts[va])))

    x = torch.as_tensor(acts, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    pos, neg = y == 1, y == 0
    split = _real_split(int(pos.sum()), int(neg.sum()), job_seed + 31)

    def train_vq(c_loss_scale: float):
        set_global_determinism(job_seed)
        return train_one_block(x, y, epochs=20, lr=1e-3, batch_size=32, num_embeddings=CODEBOOK, n_features=UNITS,
                               head_dim=x.shape[1], c_loss_scale=c_loss_scale, min_pplx_ratio=0.0, patience=30,
                               device=CPU, rng_seed=job_seed + 21)[0]

    def gru_auc(codes) -> float:
        # Same GRU init across variants, so only the codes differ.
        set_global_determinism(job_seed + 7)
        return float(train_and_evaluate_prior(*codes, UNITS, CODEBOOK, num_epochs=10, batch_size=32, lr=1e-3, device=CPU,
                                              rng_seed=job_seed + 31, grad_clip=1.0, eval_batch_size=512)[0])

    codes = _codes(train_vq(1e-3), x, pos, neg)
    out["R0"] = gru_auc(codes)
    out["B"] = _logreg_auc(codes[0].flatten(1).numpy(), codes[1].flatten(1).numpy(), split, seed)
    out["A"] = gru_auc(_codes(train_vq(0.0), x, pos, neg))
    set_global_determinism(job_seed)
    untrained = SimVQForLLM(x.shape[1], n_features=UNITS, num_embeddings=CODEBOOK, commitment_cost=0.25)
    out["C"] = gru_auc(_codes(untrained, x, pos, neg))
    out["D"] = _logreg_auc(x[pos].numpy(), x[neg].numpy(), split, seed)
    return layer, head, out, time.time() - t0


def fold_rows(fold: int, sep_labels: list):
    train, val, _ = fold_split(N_Q, NUM_FOLD, fold, SEED, VAL_RATIO)
    usable = np.concatenate([train, val])
    labels = np.concatenate([sep_labels[i] for i in usable]).astype(np.int64)
    role = np.concatenate([np.zeros(len(sep_labels[i]), np.int8) for i in train] + [np.ones(len(sep_labels[i]), np.int8) for i in val])
    return usable, labels, role


def layer_acts(sep_acts: list, usable: np.ndarray, layer: int) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([sep_acts[i][:, layer] for i in usable], axis=0))


def compute_fold(fold: int, sep_acts: list, sep_labels: list, workers: int) -> dict:
    path = OUT_DIR / f"fold{fold}.json"
    if path.exists():
        print(f"fold {fold}: loading saved scores from {path}")
        raw = json.loads(path.read_text())
        return {v: {tuple(map(int, k.split(","))): s for k, s in d.items()} for v, d in raw.items()}

    usable, labels, role = fold_rows(fold, sep_labels)
    n_layers, n_heads = sep_acts[0].shape[1], sep_acts[0].shape[2]
    layers = {l: layer_acts(sep_acts, usable, l) for l in range(n_layers)}
    scores: dict = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(score_head, l, h, layers[l][:, h, :], labels, role, SEED) for l in range(n_layers) for h in range(n_heads)]
        bar = progress(None, total=len(futs), desc=f"fold {fold}: ablations (heads, {workers} workers)", ncols=100)
        for fut in as_completed(futs):
            l, h, out, _ = fut.result()
            for variant, s in out.items():
                scores.setdefault(variant, {})[(l, h)] = s
            bar.update(1)
        bar.close()
    print(f"fold {fold}: scored {n_layers * n_heads} heads in {time.time() - t0:.0f}s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({v: {f"{l},{h}": s for (l, h), s in d.items()} for v, d in scores.items()}))
    return scores


def top_k(scores: dict) -> set:
    ranked = sorted(sorted(kv for kv in scores.items() if kv[1] != 0), key=lambda kv: kv[1], reverse=True)
    return {lh for lh, _ in ranked[:TOP_K]}


def iti_top_k(acc: dict, n_layers: int, n_heads: int) -> set:
    # src/iti/locate.py:get_top_heads ordering, ties included.
    accs = np.array([acc[(l, h)] for l in range(n_layers) for h in range(n_heads)])
    return {(int(i // n_heads), int(i % n_heads)) for i in np.argsort(accs)[::-1][:TOP_K]}


def spread(heads: set, n_layers: int) -> tuple[int, int]:
    counts = np.bincount([l for l, _ in heads], minlength=n_layers)
    return int((counts > 0).sum()), int(counts.max())


def layer_r2(scores: dict, n_layers: int, n_heads: int) -> float:
    s = np.array([[scores[(l, h)] for h in range(n_heads)] for l in range(n_layers)])
    return float(1 - ((s - s.mean(1, keepdims=True)) ** 2).sum() / ((s - s.mean()) ** 2).sum())


def actual_heads(run: Path, fold: int) -> set:
    return {(int(l), int(h)) for l, h in json.loads(run.read_text())["folds"][fold]["heads"]}


def report(fold: int, scores: dict, n_layers: int, n_heads: int) -> None:
    keys = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    real_cached = real_scores(fold)
    scores = {"REAL": real_cached, **scores}
    real_act, iti_act = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold)
    vec = {v: np.array([d[k] for k in keys]) for v, d in scores.items()}

    rng = np.random.default_rng(0)
    draws = [{keys[i] for i in rng.choice(len(keys), TOP_K, replace=False)} for _ in range(2000)]
    rand = np.array([[*spread(d, n_layers), len(d & real_act), len(d & iti_act)] for d in draws]).mean(0)

    print(f"\n=== fold {fold}: top-{TOP_K} of {len(keys)} heads ===")
    print(f"{'variant':34s} {'layers':>6s} {'max/L':>6s} {'∩REAL':>6s} {'∩ITI':>6s} {'ρ REAL':>7s} {'ρ ITI':>6s} {'layerR²':>8s} {'median':>7s}")
    for name, label in ROWS:
        if name == "random":
            print(f"{label:34s} {rand[0]:6.1f} {rand[1]:6.1f} {rand[2]:6.1f} {rand[3]:6.1f} {'-':>7s} {'-':>6s} {'-':>8s} {'-':>7s}")
            continue
        top = iti_top_k(scores[name], n_layers, n_heads) if name == "ITI" else top_k(scores[name])
        n_l, max_l = spread(top, n_layers)
        rho_real = spearmanr(vec[name], vec["REAL"])[0]
        rho_iti = spearmanr(vec[name], vec["ITI"])[0]
        print(f"{label:34s} {n_l:6d} {max_l:6d} {len(top & real_act):6d} {len(top & iti_act):6d} {rho_real:7.2f} {rho_iti:6.2f} "
              f"{layer_r2(scores[name], n_layers, n_heads):8.2f} {np.median(vec[name]):7.3f}")
    print(f"harness check: recomputed ITI top-{TOP_K} matches the ITI run's heads on "
          f"{len(iti_top_k(scores['ITI'], n_layers, n_heads) & iti_act)}/{TOP_K}; "
          f"cached REAL top-{TOP_K} matches the REAL run's heads on {len(top_k(real_cached) & real_act)}/{TOP_K}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--smoke", action="store_true", help="score one head in-process, print it, and exit")
    args = parser.parse_args()

    if not args.smoke:
        save_report("real_ablations")
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    n_layers, n_heads = sep_acts[0].shape[1], sep_acts[0].shape[2]

    if args.smoke:
        usable, labels, role = fold_rows(0, sep_labels)
        acts = layer_acts(sep_acts, usable, 16)[:, 13, :]
        _, _, out, dt = score_head(16, 13, acts, labels, role, SEED)
        print(f"smoke: fold 0 layer 16 head 13 -> {out} in {dt:.1f}s")
        return

    for fold in args.folds:
        report(fold, compute_fold(fold, sep_acts, sep_labels, args.workers), n_layers, n_heads)
    print("\n∩ = heads shared with the 48 a method actually steered with. ρ = Spearman over all heads. "
          "layerR² = share of score variance explained by layer alone.")


if __name__ == "__main__":
    main()
