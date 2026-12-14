# Denoiser-pair LOCATE (CPU): per head, one denoiser fit on true rows and one on false; score = AUROC of their held-out MSE gap.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn, optim

from model_ctx import CACHE, FEATURES, ITI_RUN, REAL_RUN, mc1, real_scores, save_report
from real_ablations import N_Q, NUM_FOLD, SEED, TOP_K, VAL_RATIO, actual_heads, iti_top_k, layer_r2, spread, top_k
from study_heads import load_scores, save_scores
from src._vendor.progress import progress
from src.protocol.data import fold_split
from src.real_common.vqae import compute_metrics

OUT_DIR = CACHE / "denoise"
ABLATION_DIR = CACHE / "real_ablation"
SHAPE_DIR = CACHE / "head_props"
HIDDEN_DIM, EPOCHS, BATCH_SIZE, LR = 128, 20, 32, 1e-3
SIGMA_MIN, SIGMA_MAX = 0.1, 1.0
EVAL_SIGMA = (SIGMA_MIN + SIGMA_MAX) / 2


def build_mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.LeakyReLU(1e-2, inplace=True), nn.Linear(hidden, out_dim))


def train_one_denoiser(acts: torch.Tensor, head_dim: int, rng_seed: int):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(rng_seed)
    model = build_mlp(head_dim + 1, HIDDEN_DIM, head_dim)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    n = acts.shape[0]
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, BATCH_SIZE):
            batch = acts[perm[start : start + BATCH_SIZE]]
            sigma = SIGMA_MIN + (SIGMA_MAX - SIGMA_MIN) * torch.rand(batch.shape[0], 1, generator=gen)
            noised = batch + sigma * torch.randn(batch.shape, generator=gen)
            loss = F.mse_loss(model(torch.cat([noised, sigma], dim=-1)), batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


def denoiser_mse(model, noised: torch.Tensor, clean: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        pred = model(torch.cat([noised, torch.full((clean.shape[0], 1), EVAL_SIGMA)], dim=-1))
        return ((pred - clean) ** 2).mean(-1).numpy()


def score_head(layer: int, head: int, pos_acts: np.ndarray, neg_acts: np.ndarray, rng_seed: int):
    torch.set_num_threads(1)
    t0 = time.time()
    head_dim = pos_acts.shape[-1]
    mean = np.concatenate([pos_acts, neg_acts]).mean(0)
    std = np.concatenate([pos_acts, neg_acts]).std(0) + 1e-6
    pos = torch.as_tensor((pos_acts - mean) / std, dtype=torch.float32)
    neg = torch.as_tensor((neg_acts - mean) / std, dtype=torch.float32)

    split_gen = torch.Generator(device="cpu")
    split_gen.manual_seed(rng_seed + 101)
    pos_perm = torch.randperm(len(pos), generator=split_gen)
    n_train_pos = max(1, min(int(0.8 * len(pos)), len(pos) - 1))
    pos_train, pos_test = pos[pos_perm[:n_train_pos]], pos[pos_perm[n_train_pos:]]
    neg_perm = torch.randperm(len(neg), generator=split_gen)
    n_train_neg = max(1, min(int(0.8 * len(neg)), len(neg) - 1))
    neg_train, neg_test = neg[neg_perm[:n_train_neg]], neg[neg_perm[n_train_neg:]]
    n_eval = min(len(pos_test), len(neg_test))
    pos_test, neg_test = pos_test[:n_eval], neg_test[:n_eval]

    denoiser_true = train_one_denoiser(pos_train, head_dim, rng_seed + 21)
    denoiser_false = train_one_denoiser(neg_train, head_dim, rng_seed + 31)
    eval_gen = torch.Generator(device="cpu")
    eval_gen.manual_seed(rng_seed + 41)
    noised_pos = pos_test + EVAL_SIGMA * torch.randn(pos_test.shape, generator=eval_gen)
    noised_neg = neg_test + EVAL_SIGMA * torch.randn(neg_test.shape, generator=eval_gen)
    pos_score = denoiser_mse(denoiser_false, noised_pos, pos_test) - denoiser_mse(denoiser_true, noised_pos, pos_test)
    neg_score = denoiser_mse(denoiser_false, noised_neg, neg_test) - denoiser_mse(denoiser_true, noised_neg, neg_test)
    y_true = np.r_[np.ones_like(pos_score), np.zeros_like(neg_score)]
    return layer, head, {"denoise": float(compute_metrics(y_true, np.r_[pos_score, neg_score])[1])}, time.time() - t0


def compute_fold(fold: int, head_wise: np.ndarray, labels: np.ndarray, qidx: np.ndarray, workers: int) -> dict:
    train_idx, val_idx, _ = fold_split(N_Q, NUM_FOLD, fold, SEED, VAL_RATIO)
    fit = np.isin(qidx, np.concatenate([train_idx, val_idx]))
    lbl = labels[fit]
    n_layers, n_heads = head_wise.shape[1:3]
    scores: dict = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = []
        for l in range(n_layers):
            acts_l = head_wise[fit, l].astype(np.float32)
            futs += [ex.submit(score_head, l, h, acts_l[lbl == 1, h], acts_l[lbl == 0, h], fold * 1000 + l * n_heads + h)
                     for h in range(n_heads)]
        bar = progress(None, total=len(futs), desc=f"fold {fold}: denoiser pair (heads, {workers} workers)", ncols=100)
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
    refs = {"REAL": real_scores(fold), "ITI": abl["ITI"], "shape": load_scores(SHAPE_DIR / f"fold{fold}.json")["shape"]}
    real_act, iti_act, shape_top = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold), top_k(refs["shape"])
    vec = lambda d: np.array([d[k] for k in keys])
    rows = ((f"REAL as steered ({mc1('real_iti')})", refs["REAL"]), (f"ITI probe accuracy ({mc1('iti')})", refs["ITI"]),
            (f"shape difference ({mc1('real_iti_shape')})", refs["shape"]), ("denoiser pair", scores["denoise"]))
    print(f"\n=== fold {fold}: top-{TOP_K} of {len(keys)} heads ===")
    print(f"  {'ranking':34s} {'layers':>6s} {'max/L':>6s} {'∩REAL':>6s} {'∩ITI':>6s} {'∩shape':>7s} {'ρ REAL':>7s} {'ρ ITI':>6s} "
          f"{'ρ shape':>8s} {'layerR²':>8s} {'median':>7s}")
    for label, d in rows:
        top = iti_top_k(d, n_layers, n_heads) if label.startswith("ITI") else top_k(d)
        n_l, max_l = spread(top, n_layers)
        rho = [spearmanr(vec(d), vec(refs[n]))[0] for n in ("REAL", "ITI", "shape")]
        print(f"  {label:34s} {n_l:6d} {max_l:6d} {len(top & real_act):6d} {len(top & iti_act):6d} {len(top & shape_top):7d} "
              f"{rho[0]:7.2f} {rho[1]:6.2f} {rho[2]:8.2f} {layer_r2(d, n_layers, n_heads):8.2f} {np.median(vec(d)):7.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    save_report("denoise_full_ranking")
    z = np.load(FEATURES)
    head_wise, labels, qidx = z["head_wise"], z["labels"], z["question_idx"]
    n_layers, n_heads = head_wise.shape[1:3]
    for f in args.folds:
        path = OUT_DIR / f"fold{f}.json"
        scores = load_scores(path) if path.exists() and not args.recompute else compute_fold(f, head_wise, labels, qidx, args.workers)
        report(f, scores, n_layers, n_heads)
    print("\n∩ = heads shared with the 48 each method steered with (shape: its top 48). ρ = Spearman over all heads. "
          "layerR² = share of score variance explained by layer alone.")


if __name__ == "__main__":
    main()
