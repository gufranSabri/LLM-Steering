# LOCATE with a diffusion-style density model in place of REAL's GRU priors: per head, one denoiser fit on the true rows and one on
# the false rows (denoising score matching over a range of noise levels). A held-out row scores by how much better the true denoiser
# reconstructs it than the false one, summed over noise levels (a likelihood-ratio proxy); the head scores by the AUROC of that gap.
# compress squeezes each head first (pca or an unsupervised autoencoder) and segments cuts the result into blocks with their own
# denoisers, as REAL's VQ-AE cuts a head into 8 codes; with the defaults the head is denoised whole, as before these options existed.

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


class SegmentDenoiser(nn.Module):
    # One independent two-layer denoiser per segment, all run at once: input (rows, segments, dim) and each segment's noise level.
    def __init__(self, segments: int, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(segments, dim + 1, hidden).uniform_(-(dim + 1) ** -0.5, (dim + 1) ** -0.5))
        self.b1 = nn.Parameter(torch.zeros(segments, hidden))
        self.w2 = nn.Parameter(torch.empty(segments, hidden, dim).uniform_(-hidden ** -0.5, hidden ** -0.5))
        self.b2 = nn.Parameter(torch.zeros(segments, dim))

    def forward(self, noised: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(torch.einsum("bsi,sih->bsh", torch.cat([noised, sigma], -1), self.w1) + self.b1, 1e-2)
        return torch.einsum("bsh,sho->bso", h, self.w2) + self.b2


def train_segment_denoiser(x: torch.Tensor, s: dict, seed: int) -> SegmentDenoiser:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = SegmentDenoiser(x.shape[1], x.shape[2], s["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    for _ in range(s["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for start in range(0, len(x), s["batch_size"]):
            clean = x[perm[start : start + s["batch_size"]]]
            sigma = s["sigma_min"] + (s["sigma_max"] - s["sigma_min"]) * torch.rand(len(clean), x.shape[1], 1, generator=gen)
            loss = F.mse_loss(model(clean + sigma * torch.randn(clean.shape, generator=gen), sigma), clean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def fit_compressor(fit: np.ndarray, s: dict, seed: int):
    # Unsupervised: both classes pooled, no labels. Returns a function mapping (rows, head_dim) to (rows, latent_dim).
    if s["compress"] == "none":
        return lambda a: a
    if s["compress"] == "pca":
        basis = np.linalg.svd(fit, full_matrices=False)[2][: s["latent_dim"]].T
        return lambda a: a @ basis
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    dim, hidden, latent = fit.shape[1], s["hidden"], s["latent_dim"]
    enc = nn.Sequential(nn.Linear(dim, hidden), nn.LeakyReLU(1e-2), nn.Linear(hidden, latent))
    dec = nn.Sequential(nn.Linear(latent, hidden), nn.LeakyReLU(1e-2), nn.Linear(hidden, dim))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=s["lr"])
    x = torch.as_tensor(fit, dtype=torch.float32)
    for _ in range(s["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for start in range(0, len(x), s["batch_size"]):
            batch = x[perm[start : start + s["batch_size"]]]
            loss = F.mse_loss(dec(enc(batch)), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    enc.eval()

    def encode(a: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return enc(torch.as_tensor(a, dtype=torch.float32)).numpy()

    return encode


def _segmented_gap(pos: np.ndarray, neg: np.ndarray, ptr, pte, ntr, nte, seed: int, s: dict) -> np.ndarray:
    fit_raw = np.concatenate([pos[ptr], neg[ntr]])
    # One scale for the whole head, not one per dimension, so the compressor still sees which directions carry the variance.
    centre, scale = fit_raw.mean(0), np.sqrt(fit_raw.var(0).mean()) + 1e-6
    encode = fit_compressor((fit_raw - centre) / scale, s, seed + 11)
    lat = lambda a: encode((a - centre) / scale)
    fit = lat(fit_raw)
    mean, std = fit.mean(0), fit.std(0) + 1e-6
    n_seg = s["segments"]
    if fit.shape[1] % n_seg:
        raise ValueError(f"diffusion_iti: {fit.shape[1]} dims can't be cut into {n_seg} equal segments")
    z = lambda a: torch.as_tensor((lat(a) - mean) / std, dtype=torch.float32).reshape(len(a), n_seg, -1)
    denoise_true, denoise_false = train_segment_denoiser(z(pos[ptr]), s, seed + 21), train_segment_denoiser(z(neg[ntr]), s, seed + 31)

    test = z(np.concatenate([pos[pte], neg[nte]]))
    gen = torch.Generator().manual_seed(seed + 41)
    gap = torch.zeros(len(test))
    with torch.no_grad():
        for sigma in np.linspace(s["sigma_min"], s["sigma_max"], s["eval_levels"]):
            level = torch.full((len(test), n_seg, 1), float(sigma))
            noised = test + float(sigma) * torch.randn(test.shape, generator=gen)
            err = lambda model: ((model(noised, level) - test) ** 2).mean(-1).sum(-1)
            gap += err(denoise_false) - err(denoise_true)
    return gap.numpy()


def denoiser_auroc(acts: np.ndarray, labels: np.ndarray, seed: int, s: dict) -> float:
    pos, neg = acts[labels == 1], acts[labels == 0]
    ptr, pte, ntr, nte = real_split(len(pos), len(neg), seed)
    y = np.r_[np.ones(len(pte)), np.zeros(len(nte))]
    if s.get("compress", "none") != "none" or s.get("segments", 1) != 1:
        return compute_metrics(y, _segmented_gap(pos, neg, ptr, pte, ntr, nte, seed, s))[1]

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
    return compute_metrics(y, gap.numpy())[1]


def rank_heads(ctx, fold) -> list:
    return score_heads(ctx, fold, "diffusion_iti", denoiser_auroc, ctx.cfg.method)
