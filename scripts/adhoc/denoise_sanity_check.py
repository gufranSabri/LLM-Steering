# Offline sanity check for the proposed denoiser LOCATE scorer (docs/real_denoise_iti_spec.md), before implementing
# it as a full method. Reuses the cached o-site feature bank and REAL's cached VQ-AE ranking from an existing
# real_iti run -- no GPU/model load, no training infra, just: does a trained-from-scratch denoiser-pair AUROC
# look sane and does it agree/disagree with REAL's VQ-AE AUROC on the same heads?

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.protocol.data import fold_split
from src.real_common.vqae import compute_metrics

FEATURES = Path("cache/features/qwen2.5_7b_instruct_tqa_mc2_fp16.npz")
RANKING = Path(
    "cache/real_head_sorted/Model_Qwen2.5-7B-Instruct_fold_{fold}_seed_42_top_heads_layer_total_codebook_32_units_8_pratio_0.0_784.npy"
)
N_QUESTIONS = 817
SEED = 42
VAL_RATIO = 0.2
NUM_FOLD = 2

HIDDEN_DIM = 128
EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-3
SIGMA_MIN, SIGMA_MAX = 0.1, 1.0
EVAL_SIGMA = (SIGMA_MIN + SIGMA_MAX) / 2


def build_mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.LeakyReLU(1e-2, inplace=True), nn.Linear(hidden, out_dim))


def train_one_denoiser(acts: torch.Tensor, *, epochs, lr, batch_size, hidden_dim, head_dim, sigma_min, sigma_max, device, rng_seed):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(rng_seed)
    model = build_mlp(head_dim + 1, hidden_dim, head_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    n = acts.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            batch = acts[perm[start : start + batch_size]].to(device)
            sigma = (sigma_min + (sigma_max - sigma_min) * torch.rand(batch.shape[0], 1, generator=gen)).to(device)
            noised = batch + sigma * torch.randn(batch.shape, generator=gen).to(device)
            pred = model(torch.cat([noised, sigma], dim=-1))
            loss = F.mse_loss(pred, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


def denoiser_mse(model, noised: torch.Tensor, clean: torch.Tensor, sigma: float, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        pred = model(torch.cat([noised.to(device), torch.full((clean.shape[0], 1), sigma, device=device)], dim=-1))
        return ((pred.cpu() - clean) ** 2).mean(-1).numpy()


def score_head(pos_acts: np.ndarray, neg_acts: np.ndarray, rng_seed: int) -> tuple[float, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head_dim = pos_acts.shape[-1]
    if len(pos_acts) == 0 or len(neg_acts) == 0:
        return 0.0, {"reason": "empty label"}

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
    if len(pos_test) < 2 or len(neg_test) < 2:
        return 0.0, {"reason": "fewer than 2 held-out rows per label"}

    denoiser_true = train_one_denoiser(
        pos_train, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, hidden_dim=HIDDEN_DIM, head_dim=head_dim,
        sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, device=device, rng_seed=rng_seed + 21,
    )
    denoiser_false = train_one_denoiser(
        neg_train, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, hidden_dim=HIDDEN_DIM, head_dim=head_dim,
        sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, device=device, rng_seed=rng_seed + 31,
    )

    eval_gen = torch.Generator(device="cpu")
    eval_gen.manual_seed(rng_seed + 41)
    # One noise draw per example, shared by both denoisers, so the true-vs-false comparison isn't confounded
    # by which denoiser happened to see an easier/harder noise instance.
    noised_pos = pos_test + EVAL_SIGMA * torch.randn(pos_test.shape, generator=eval_gen)
    noised_neg = neg_test + EVAL_SIGMA * torch.randn(neg_test.shape, generator=eval_gen)
    mse_true_on_pos = denoiser_mse(denoiser_true, noised_pos, pos_test, EVAL_SIGMA, device)
    mse_false_on_pos = denoiser_mse(denoiser_false, noised_pos, pos_test, EVAL_SIGMA, device)
    mse_true_on_neg = denoiser_mse(denoiser_true, noised_neg, neg_test, EVAL_SIGMA, device)
    mse_false_on_neg = denoiser_mse(denoiser_false, noised_neg, neg_test, EVAL_SIGMA, device)

    pos_score = mse_false_on_pos - mse_true_on_pos
    neg_score = mse_false_on_neg - mse_true_on_neg
    y_true = np.r_[np.ones_like(pos_score), np.zeros_like(neg_score)]
    y_score = np.r_[pos_score, neg_score]
    _, roc_auc, _ = compute_metrics(y_true, y_score)
    return roc_auc, {"n_test": n_eval, "mean_pos_score": float(pos_score.mean()), "mean_neg_score": float(neg_score.mean())}


def main():
    z = np.load(FEATURES)
    head_wise, labels, qidx = z["head_wise"], z["labels"], z["question_idx"]
    print(f"feature bank: {head_wise.shape} (rows x layers x heads x head_dim)")

    for fold in range(NUM_FOLD):
        print(f"\n=== fold {fold} ===")
        train_idx, val_idx, _test_idx = fold_split(N_QUESTIONS, NUM_FOLD, fold, SEED, VAL_RATIO)
        fit_mask = np.isin(qidx, np.concatenate([train_idx, val_idx]))

        ranks = np.load(str(RANKING).format(fold=fold), allow_pickle=True)
        vq_auroc = {tuple(int(x) for x in r[0]): float(r[1]) for r in ranks}
        ranked = sorted(vq_auroc.items(), key=lambda kv: kv[1], reverse=True)

        # REAL's top 5, REAL's bottom 5 (excluding exact-zero/collapsed), and 5 picked evenly from the middle.
        nonzero = [kv for kv in ranked if kv[1] > 0]
        picks = {"REAL top": nonzero[:5], "REAL bottom": nonzero[-5:], "REAL middle": nonzero[len(nonzero) // 2 - 2 : len(nonzero) // 2 + 3]}

        for group, heads in picks.items():
            print(f"  -- {group} --")
            for (layer, head), real_auc in heads:
                acts = head_wise[fit_mask, layer, head, :].astype(np.float32)
                lbl = labels[fit_mask]
                t0 = time.time()
                denoise_auc, info = score_head(acts[lbl == 1], acts[lbl == 0], rng_seed=fold * 1000 + layer * 28 + head)
                dt = time.time() - t0
                print(f"    layer {layer:2d} head {head:2d} | REAL VQ-AE AUROC {real_auc:.3f} | "
                      f"denoiser AUROC {denoise_auc:.3f} | {dt:.1f}s | {info}")


if __name__ == "__main__":
    main()
