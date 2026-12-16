# Contrastive two-arm locator (CPU): truthful and untruthful arms trained with within-question InfoNCE, scored on val questions.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

from real_ablations import (FEATURES, ITI_RUN, N_Q, NUM_FOLD, REAL_RUN, SEED, TOP_K, VAL_RATIO, actual_heads, iti_top_k, layer_r2,
                            spread, top_k)
from model_ctx import CACHE, real_scores, save_report
from study_heads import load_scores, save_scores
from src._vendor.progress import progress
from src.protocol.data import fold_split, separate_by_question
from src.real_common.vqae import build_mlp, mix_seed, set_global_determinism

OUT_DIR = CACHE / "contrastive_locate"
ABLATION_DIR = CACHE / "real_ablation"
SHAPE_DIR = CACHE / "head_props"
ARCHS = ("shared", "two")
EMBED, TAU, EPOCHS, Q_PER_BATCH, LR = 32, 0.1, 30, 16, 1e-3
SCORES = (
    ("wq", "within-question AUROC"),
    ("pool", "pooled AUROC"),
    ("wq_T", "truthful arm alone, within-question"),
    ("wq_U", "untruthful arm alone, within-question"),
    ("sided", "truthful minus untruthful arm"),
)


class TwoArm(nn.Module):
    def __init__(self, dim: int, shared: bool):
        super().__init__()
        self.shared = shared
        self.arm_t = build_mlp(dim, (dim,), EMBED)
        self.arm_u = None if shared else build_mlp(dim, (dim,), EMBED)
        self.centres = nn.Parameter(torch.randn(2, EMBED))

    def forward(self, x: torch.Tensor):
        c = F.normalize(self.centres, dim=-1)
        z_t = F.normalize(self.arm_t(x), dim=-1)
        z_u = z_t if self.shared else F.normalize(self.arm_u(x), dim=-1)
        return z_t @ c[0] / TAU, z_u @ c[1] / TAU


def _rank_loss(g: torch.Tensor, pos: torch.Tensor, same_q: torch.Tensor) -> torch.Tensor:
    # InfoNCE: each positive row against the opposite-class rows of its own question.
    mask = (same_q & ~pos[None, :]) | torch.eye(len(g), dtype=torch.bool)
    return (torch.logsumexp(torch.where(mask, g[None, :], -torch.inf), dim=1) - g)[pos].mean()


def train(x: torch.Tensor, y: torch.Tensor, q: torch.Tensor, shared: bool, seed: int) -> TwoArm:
    torch.manual_seed(seed)
    model = TwoArm(x.shape[1], shared)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    questions = torch.unique(q)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        order = questions[torch.randperm(len(questions), generator=gen)]
        for start in range(0, len(order), Q_PER_BATCH):
            rows = torch.isin(q, order[start:start + Q_PER_BATCH])
            xb, yb, qb = x[rows], y[rows], q[rows]
            g_t, g_u = model(xb)
            same_q = qb[:, None] == qb[None, :]
            loss = _rank_loss(g_t, yb, same_q) + _rank_loss(g_u, ~yb, same_q)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def _wq_auc(s: np.ndarray, y: np.ndarray, q: np.ndarray) -> float:
    aucs = []
    for qq in np.unique(q):
        st, sf = s[(q == qq) & y], s[(q == qq) & ~y]
        diff = st[:, None] - sf[None, :]
        aucs.append((diff > 0).mean() + 0.5 * (diff == 0).mean())
    return float(np.mean(aucs))


def score_head(layer: int, head: int, x_tr, y_tr, q_tr, x_va, y_va, q_va):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t0 = time.time()
    seed = mix_seed(SEED, layer, head)
    set_global_determinism(seed)
    # Per-dimension standardisation, so head size can't steer the ranking through the optimiser.
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt, xv = (torch.as_tensor((a - mu) / sd, dtype=torch.float32) for a in (x_tr, x_va))
    yv = y_va == 1
    out = {}
    for arch in ARCHS:
        model = train(xt, torch.as_tensor(y_tr == 1), torch.as_tensor(q_tr), arch == "shared", seed)
        with torch.no_grad():
            g_t, g_u = (g.numpy() for g in model(xv))
        wq_t, wq_u = _wq_auc(g_t, yv, q_va), _wq_auc(-g_u, yv, q_va)
        out |= {f"{arch}_wq": _wq_auc(g_t - g_u, yv, q_va), f"{arch}_pool": float(roc_auc_score(yv, g_t - g_u)),
                f"{arch}_wq_T": wq_t, f"{arch}_wq_U": wq_u, f"{arch}_sided": wq_t - wq_u}
    return layer, head, out, time.time() - t0


def fold_meta(fold: int, sep_labels: list):
    train_q, val_q, _ = fold_split(N_Q, NUM_FOLD, fold, SEED, VAL_RATIO)
    meta = {}
    for name, idxs in (("tr", train_q), ("va", val_q)):
        meta[name] = (idxs, np.concatenate([sep_labels[i] for i in idxs]).astype(np.int64),
                      np.concatenate([np.full(len(sep_labels[i]), i) for i in idxs]))
    return meta


def acts_for(sep_acts: list, idxs: np.ndarray, layer: int, head: int) -> np.ndarray:
    return np.concatenate([sep_acts[i][:, layer, head] for i in idxs]).astype(np.float32)


def compute_fold(fold: int, sep_acts: list, sep_labels: list, workers: int) -> dict:
    meta = fold_meta(fold, sep_labels)
    n_layers, n_heads = sep_acts[0].shape[1:3]
    scores: dict = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = []
        for l in range(n_layers):
            for h in range(n_heads):
                args = [a for name in ("tr", "va") for a in (acts_for(sep_acts, meta[name][0], l, h), *meta[name][1:])]
                futs.append(ex.submit(score_head, l, h, *args))
        bar = progress(None, total=len(futs), desc=f"fold {fold}: contrastive two-arm (heads, {workers} workers)", ncols=100)
        for fut in as_completed(futs):
            l, h, out, _ = fut.result()
            for k, v in out.items():
                scores.setdefault(k, {})[(l, h)] = v
            bar.update(1)
        bar.close()
    print(f"fold {fold}: scored {len(futs)} heads in {time.time() - t0:.0f}s")
    save_scores(OUT_DIR / f"fold{fold}.json", scores)
    return scores


def report(fold: int, scores: dict, n_layers: int, n_heads: int) -> None:
    keys = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    abl = load_scores(ABLATION_DIR / f"fold{fold}.json")
    refs = {"REAL": real_scores(fold), "R0": abl["R0"], "shape": load_scores(SHAPE_DIR / f"fold{fold}.json")["shape"], "ITI": abl["ITI"]}
    real_act, iti_act = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold)
    shape_top = top_k(refs["shape"])
    vec = lambda d: np.array([d[k] for k in keys])

    rng = np.random.default_rng(0)
    draws = [{keys[i] for i in rng.choice(len(keys), TOP_K, replace=False)} for _ in range(2000)]
    rand = np.array([[*spread(d, n_layers), len(d & real_act), len(d & iti_act), len(d & shape_top)] for d in draws]).mean(0)

    rows = [(f"ref: {n}", refs[n]) for n in ("REAL", "R0", "shape", "ITI")]
    rows += [(f"{arch} arms: {label}", scores[f"{arch}_{s}"]) for arch in ARCHS for s, label in SCORES]
    print(f"\n=== fold {fold}: top-{TOP_K} of {len(keys)} heads ===")
    print(f"  {'ranking':46s} {'layers':>6s} {'max/L':>6s} {'∩REAL':>6s} {'∩ITI':>5s} {'∩shape':>6s} {'ρ REAL':>7s} {'ρ ITI':>6s} "
          f"{'ρ shape':>7s} {'layerR²':>8s} {'median':>7s}")
    print(f"  {'random 48 (expected)':46s} {rand[0]:6.1f} {rand[1]:6.1f} {rand[2]:6.1f} {rand[3]:5.1f} {rand[4]:6.1f}")
    for label, d in rows:
        top = iti_top_k(d, n_layers, n_heads) if label == "ref: ITI" else top_k(d)
        n_l, max_l = spread(top, n_layers)
        rho = [spearmanr(vec(d), vec(refs[n]))[0] for n in ("REAL", "ITI", "shape")]
        print(f"  {label:46s} {n_l:6d} {max_l:6d} {len(top & real_act):6d} {len(top & iti_act):5d} {len(top & shape_top):6d} "
              f"{rho[0]:7.2f} {rho[1]:6.2f} {rho[2]:7.2f} {layer_r2(d, n_layers, n_heads):8.2f} {np.median(vec(d)):7.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="score fold 0 layer 16 head 13 in-process, print it, and exit")
    args = parser.parse_args()

    if not args.smoke:
        save_report("contrastive_locate")
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    n_layers, n_heads = sep_acts[0].shape[1:3]

    if args.smoke:
        meta = fold_meta(0, sep_labels)
        a = [x for name in ("tr", "va") for x in (acts_for(sep_acts, meta[name][0], 16, 13), *meta[name][1:])]
        _, _, out, dt = score_head(16, 13, *a)
        print(f"smoke: fold 0 layer 16 head 13 in {dt:.1f}s")
        for k, v in out.items():
            print(f"  {k:14s} {v:.4f}")
        return

    for f in args.folds:
        path = OUT_DIR / f"fold{f}.json"
        scores = load_scores(path) if path.exists() and not args.recompute else compute_fold(f, sep_acts, sep_labels, args.workers)
        report(f, scores, n_layers, n_heads)
    print("\n∩ = heads shared with the 48 each method steered with (shape: its top 48). ρ = Spearman over all heads. layerR² = share "
          "of score variance explained by layer alone. Warning signs from past runs: heavy overlap with ITI's heads, or ρ with "
          "ITI around 0.5 or more, preceded bad steering in all three cases seen so far.")
    print("Steer one: python3 scripts/adhoc/export_head_sets.py <name>=contrastive_locate:<e.g. two_wq>, then "
          "bash scripts/run.sh <model> real_iti <run_name> --set real_iti.head_sorted_dir=cache/head_sets/<alias>/<name> "
          "--set real_iti.adaptive_strength=false")


if __name__ == "__main__":
    main()
