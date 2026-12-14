# LOCATE with a diffusion-style density model in place of REAL's GRU priors: per head, one denoiser fit on the true rows and one on
# the false rows (denoising score matching over a range of noise levels). A held-out row scores by how much better the true denoiser
# reconstructs it than the false one, summed over noise levels (a likelihood-ratio proxy); the head scores by the AUROC of that gap.

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.real_common.per_head import real_split, score_heads
from src.real_common.vqae import compute_metrics


def train_denoiser(x: torch.Tensor, s: dict, seed: int) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    dim = x.shape[1]
    model = nn.Sequential(nn.Linear(dim + 1, s["hidden"]), nn.LeakyReLU(1e-2), nn.Linear(s["hidden"], dim))
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    for _ in range(s["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for start in range(0, len(x), s["batch_size"]):
            clean = x[perm[start : start + s["batch_size"]]]
            sigma = s["sigma_min"] + (s["sigma_max"] - s["sigma_min"]) * torch.rand(len(clean), 1, generator=gen)
            noised = clean + sigma * torch.randn(clean.shape, generator=gen)
            loss = F.mse_loss(model(torch.cat([noised, sigma], -1)), clean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def denoiser_auroc(acts: np.ndarray, labels: np.ndarray, seed: int, s: dict) -> float:
    pos, neg = acts[labels == 1], acts[labels == 0]
    ptr, pte, ntr, nte = real_split(len(pos), len(neg), seed)
    fit = np.concatenate([pos[ptr], neg[ntr]])
    mean, std = fit.mean(0), fit.std(0) + 1e-6
    z = lambda a: torch.as_tensor((a - mean) / std, dtype=torch.float32)
    denoise_true, denoise_false = train_denoiser(z(pos[ptr]), s, seed + 21), train_denoiser(z(neg[ntr]), s, seed + 31)

    test = z(np.concatenate([pos[pte], neg[nte]]))
    gen = torch.Generator().manual_seed(seed + 41)
    gap = torch.zeros(len(test))
    with torch.no_grad():
        for sigma in np.linspace(s["sigma_min"], s["sigma_max"], s["eval_levels"]):
            # One noise draw per row and level, shared by both denoisers.
            noised = torch.cat([test + float(sigma) * torch.randn(test.shape, generator=gen), torch.full((len(test), 1), float(sigma))], -1)
            gap += ((denoise_false(noised) - test) ** 2).mean(-1) - ((denoise_true(noised) - test) ** 2).mean(-1)
    return compute_metrics(np.r_[np.ones(len(pte)), np.zeros(len(nte))], gap.numpy())[1]


def rank_heads(ctx, fold) -> list:
    return score_heads(ctx, fold, "diffusion_iti", denoiser_auroc, ctx.cfg.method)
