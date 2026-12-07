# The VQ-AE + autoregressive scoring prior from REAL's paper (docs/real.pdf,
# Sec 3.1-3.2, Eq. 3-10). One VQ-AE (and two GRU priors) is trained PER HEAD,
# on that head's own last-token activations across the training set -- but
# every head within a layer shares the same N training rows and the same
# architecture/hyperparameters, differing only in feature VALUES. So instead
# of a Python loop over heads (each a separate tiny model + optimizer +
# training loop -- ~900 heads' worth of CUDA-launch overhead dominating any
# real compute for a model this small), everything here is batched over a
# leading `num_heads` dimension: one optimizer, one training loop, H
# independent sets of weights trained in parallel via batched matmul
# (einsum/bmm). Mathematically identical to training H separate models --
# each head's weights never see another head's data -- just not literally H
# separate nn.Module instances.
#
# src/real_common/locate.py drives the per-layer train-then-score loop
# (shared by real_iti and real_lofit).

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedVQAE(nn.Module):
    # Eq. 3-5, batched over H independent heads. Encoder/decoder: one-layer
    # MLP halving the dim (Appendix A.1: "both encoder and decoder use a
    # one-layer MLP to halve the original hidden dim"), i.e.
    # embed_dim = head_dim // 2. Each head gets its OWN encoder/decoder/
    # codebook weights (an (H, ...) leading dim per parameter) -- nothing is
    # shared or averaged across heads; batching only means these H models
    # run as one set of batched ops instead of H sequential ones.
    def __init__(self, num_heads: int, head_dim: int, num_semantic_units: int, codebook_size: int):
        super().__init__()
        if head_dim % num_semantic_units != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by num_semantic_units={num_semantic_units}"
            )
        embed_dim = head_dim // 2
        if embed_dim % num_semantic_units != 0:
            raise ValueError(
                f"embed_dim={embed_dim} (head_dim // 2) must be divisible by "
                f"num_semantic_units={num_semantic_units}"
            )
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_semantic_units = num_semantic_units
        self.unit_dim = embed_dim // num_semantic_units
        self.codebook_size = codebook_size

        # (H, in, out) weight batches + (H, out) biases -- einsum stands in for H independent nn.Linear layers.
        bound_enc = 1.0 / np.sqrt(head_dim)
        bound_dec = 1.0 / np.sqrt(embed_dim)
        self.enc_w = nn.Parameter(torch.empty(num_heads, head_dim, embed_dim).uniform_(-bound_enc, bound_enc))
        self.enc_b = nn.Parameter(torch.zeros(num_heads, embed_dim))
        self.dec_w = nn.Parameter(torch.empty(num_heads, embed_dim, head_dim).uniform_(-bound_dec, bound_dec))
        self.dec_b = nn.Parameter(torch.zeros(num_heads, head_dim))
        self.codebook = nn.Parameter(torch.randn(num_heads, codebook_size, self.unit_dim) * 0.1)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        # h: (H, N, head_dim) -> z: (H, N, U, unit_dim)
        z = torch.bmm(h, self.enc_w) + self.enc_b.unsqueeze(1)  # (H, N, embed_dim)
        return z.view(self.num_heads, h.shape[1], self.num_semantic_units, self.unit_dim)

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: (H, N, U, unit_dim) -> (codes (H, N, U) long, z_q (H, N, U, unit_dim)), Eq. 4, per-head codebook.
        H, N, U, D = z.shape
        flat = z.reshape(H, N * U, D)  # (H, N*U, D)
        dist = (
            flat.pow(2).sum(-1, keepdim=True)
            - 2 * torch.bmm(flat, self.codebook.transpose(1, 2))
            + self.codebook.pow(2).sum(-1).unsqueeze(1)
        )  # (H, N*U, K)
        codes = dist.argmin(dim=-1)  # (H, N*U)
        z_q = torch.gather(
            self.codebook, 1, codes.unsqueeze(-1).expand(-1, -1, D)
        ).view(H, N, U, D)
        return codes.view(H, N, U), z_q

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        # z_q: (H, N, U, unit_dim) -> (H, N, head_dim)
        flat = z_q.reshape(self.num_heads, z_q.shape[1], -1)
        return torch.bmm(flat, self.dec_w) + self.dec_b.unsqueeze(1)

    def forward(self, h: torch.Tensor) -> dict:
        # h: (H, N, head_dim)
        z = self.encode(h)
        codes, z_q = self.quantize(z)
        z_q_st = z + (z_q - z).detach()  # straight-through estimator
        h_hat = self.decode(z_q_st)
        return {"z": z, "z_q": z_q, "z_q_st": z_q_st, "codes": codes, "h_hat": h_hat}


def vq_loss(h: torch.Tensor, out: dict, commitment_beta: float) -> torch.Tensor:
    # Eq. 5: reconstruction + codebook + beta * commitment. h/out tensors
    # carry a leading H dim; mean reduction pools over (H, N, ...) equally,
    # matching "one head's own loss, averaged over H independent heads"
    # since every head has the same N and the losses don't mix across H.
    recon = F.mse_loss(out["h_hat"], h)
    codebook = F.mse_loss(out["z_q"], out["z"].detach())
    commitment = F.mse_loss(out["z"], out["z_q"].detach())
    return recon + codebook + commitment_beta * commitment


def supervised_contrastive_loss(z_q: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    # Eq. 6, batched over H heads, on the quantized embeddings flattened
    # across semantic units (z_q: (H, N, U, unit_dim) -> (H, N, U*unit_dim)).
    # Pulls same-label rows together, pushes different-label rows apart,
    # WITHIN each head's own (N, N) similarity matrix -- labels are shared
    # across heads (same questions), but similarities are never computed
    # across heads, so this is H independent contrastive losses, batched.
    H, N = z_q.shape[0], z_q.shape[1]
    z = F.normalize(z_q.reshape(H, N, -1), dim=-1)
    sim = torch.bmm(z, z.transpose(1, 2)) / temperature  # (H, N, N)
    diag_mask = torch.eye(N, dtype=torch.bool, device=z.device).unsqueeze(0).expand(H, -1, -1)
    sim = sim.masked_fill(diag_mask, float("-inf"))

    same_label = (labels.unsqueeze(0) == labels.unsqueeze(1)).unsqueeze(0).expand(H, -1, -1).clone()  # (H, N, N)
    same_label.masked_fill_(diag_mask, False)
    has_positive = same_label.any(dim=-1)  # (H, N)
    if not has_positive.any():
        return z.new_zeros(())

    log_denom = torch.logsumexp(sim, dim=-1, keepdim=True)  # (H, N, 1)
    log_prob = sim - log_denom  # (H, N, N)

    pos_count = same_label.sum(dim=-1).clamp(min=1)  # (H, N)
    per_anchor = (log_prob * same_label).sum(dim=-1) / pos_count  # (H, N)
    return -per_anchor[has_positive].mean()


def train_vqae_batch(
    activations: np.ndarray, labels: np.ndarray, num_semantic_units: int, codebook_size: int,
    commitment_beta: float, contrastive_weight: float, contrastive_temperature: float,
    epochs: int, lr: float, batch_size: int, device: torch.device,
) -> BatchedVQAE:
    # activations: (N, H, head_dim), labels: (N,) in {0, 1} -- ALL heads of one layer's training rows.
    n, num_heads, head_dim = activations.shape
    model = BatchedVQAE(num_heads, head_dim, num_semantic_units, codebook_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # (N, H, D) -> (H, N, D): H becomes the leading batch dim every op above expects.
    h_all = torch.as_tensor(activations, dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
    y_all = torch.as_tensor(labels, dtype=torch.long, device=device)

    model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            h, y = h_all[:, idx, :], y_all[idx]
            out = model(h)
            loss = vq_loss(h, out, commitment_beta)
            if contrastive_weight > 0 and h.shape[1] > 1:
                loss = loss + contrastive_weight * supervised_contrastive_loss(
                    out["z_q_st"], y, contrastive_temperature
                )
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    return model


@torch.no_grad()
def encode_codes_batch(model: BatchedVQAE, activations: np.ndarray, device: torch.device) -> np.ndarray:
    # activations: (N, H, head_dim) -> codes: (H, N, U) int64, the discrete code sequence per (head, row).
    h = torch.as_tensor(activations, dtype=torch.float32, device=device).permute(1, 0, 2).contiguous()
    z = model.encode(h)
    codes, _ = model.quantize(z)
    return codes.cpu().numpy()


class BatchedCodePrior(nn.Module):
    # Eq. 8: p_theta(kappa_1:U) = prod_u p_theta(kappa_u | kappa_1:u-1), a
    # lightweight GRU over the discrete code sequence, batched over H
    # independent heads -- each head gets its own embedding table, GRU
    # weights, output head, and start token; nn.GRU itself can't express
    # per-batch-element-independent weights, so the GRU recurrence is
    # unrolled by hand over U (typically 8) steps with batched (H, ...)
    # weight matrices via einsum, equivalent to H separate single-layer GRUs
    # run in lockstep.
    def __init__(self, num_heads: int, codebook_size: int, hidden_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.codebook_size = codebook_size

        self.embed = nn.Parameter(torch.randn(num_heads, codebook_size, hidden_dim) * 0.1)
        self.start = nn.Parameter(torch.zeros(num_heads, hidden_dim))

        # GRU cell weights, PyTorch's own gate layout (reset, update, new), batched over H.
        bound = 1.0 / np.sqrt(hidden_dim)
        self.w_ih = nn.Parameter(torch.empty(num_heads, hidden_dim, 3 * hidden_dim).uniform_(-bound, bound))
        self.w_hh = nn.Parameter(torch.empty(num_heads, hidden_dim, 3 * hidden_dim).uniform_(-bound, bound))
        self.b_ih = nn.Parameter(torch.zeros(num_heads, 3 * hidden_dim))
        self.b_hh = nn.Parameter(torch.zeros(num_heads, 3 * hidden_dim))

        bound_out = 1.0 / np.sqrt(hidden_dim)
        self.out_w = nn.Parameter(torch.empty(num_heads, hidden_dim, codebook_size).uniform_(-bound_out, bound_out))
        self.out_b = nn.Parameter(torch.zeros(num_heads, codebook_size))

    def _gru_cell(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        # x_t, h_prev: (H, N, hidden) -> h_next: (H, N, hidden). Standard GRU cell math
        # (PyTorch's own formulation), batched over H via bmm instead of H separate nn.GRUCells.
        gi = torch.bmm(x_t, self.w_ih) + self.b_ih.unsqueeze(1)  # (H, N, 3*hidden)
        gh = torch.bmm(h_prev, self.w_hh) + self.b_hh.unsqueeze(1)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1 - z) * n + z * h_prev

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (H, N) long -- ONE class's (+ or -) code at position u, called once per u by
        # log_likelihood's unroll (NOT (H, N, U) -- see note there on why U is unrolled outside).
        raise NotImplementedError("use log_likelihood(), which drives the per-position unroll directly")

    def log_likelihood(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (H, N, U) long -> (H, N) sum_u log p(kappa_u | kappa_<u).
        # U (num_semantic_units, typically 8) is small and fixed, so the
        # recurrence is unrolled in Python here -- U sequential _gru_cell
        # calls instead of nn.GRU's fused multi-step kernel, but each call
        # is already batched across H*N, which is what actually mattered
        # for the original bottleneck (H separate models x epochs, not U
        # steps within one already-batched model).
        H, N, U = codes.shape
        h_prev = self.start.unsqueeze(1).expand(-1, N, -1).contiguous()  # (H, N, hidden)
        log_probs_per_step = []
        prev_code = None
        for u in range(U):
            if u == 0:
                x_t = h_prev.new_zeros(H, N, self.hidden_dim)  # BOS: fed nothing, matches start-token convention
            else:
                x_t = torch.gather(
                    self.embed.unsqueeze(1).expand(-1, N, -1, -1), 2,
                    prev_code.view(H, N, 1, 1).expand(-1, -1, 1, self.hidden_dim),
                ).squeeze(2)
            h_prev = self._gru_cell(x_t, h_prev)
            logits_u = torch.bmm(h_prev, self.out_w) + self.out_b.unsqueeze(1)  # (H, N, K)
            log_probs_per_step.append(F.log_softmax(logits_u, dim=-1))
            prev_code = codes[:, :, u]

        log_probs = torch.stack(log_probs_per_step, dim=2)  # (H, N, U, K)
        token_ll = torch.gather(log_probs, -1, codes.unsqueeze(-1)).squeeze(-1)  # (H, N, U)
        return token_ll.sum(dim=-1)  # (H, N)

    def _logits_for_training(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (H, N, U) long -> logits (H, N, U, K), teacher-forced (BOS-shifted)
        # training targets -- same recurrence as log_likelihood but returns raw
        # logits (for cross-entropy) instead of the gathered log-likelihood.
        H, N, U = codes.shape
        h_prev = self.start.unsqueeze(1).expand(-1, N, -1).contiguous()
        logits_per_step = []
        prev_code = None
        for u in range(U):
            if u == 0:
                x_t = h_prev.new_zeros(H, N, self.hidden_dim)
            else:
                x_t = torch.gather(
                    self.embed.unsqueeze(1).expand(-1, N, -1, -1), 2,
                    prev_code.view(H, N, 1, 1).expand(-1, -1, 1, self.hidden_dim),
                ).squeeze(2)
            h_prev = self._gru_cell(x_t, h_prev)
            logits_per_step.append(torch.bmm(h_prev, self.out_w) + self.out_b.unsqueeze(1))
            prev_code = codes[:, :, u]
        return torch.stack(logits_per_step, dim=2)  # (H, N, U, K)


def train_code_prior_batch(
    codes: np.ndarray, hidden_dim: int, codebook_size: int, epochs: int, lr: float, device: torch.device,
) -> BatchedCodePrior:
    # codes: (H, N, U) int64 -- discrete code sequences for ONE class (+ or
    # -, Eq. 8), ALL heads of one layer at once. labels are per-example (not
    # per-head), so the +/- class split selects the SAME row indices for
    # every head -- N is identical across the H dimension here, never
    # ragged, so no padding/masking is needed.
    num_heads = codes.shape[0]
    model = BatchedCodePrior(num_heads, codebook_size, hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    codes_t = torch.as_tensor(codes, dtype=torch.long, device=device)

    model.train()
    for _epoch in range(epochs):
        logits = model._logits_for_training(codes_t)  # (H, N, U, K)
        loss = F.cross_entropy(logits.reshape(-1, codebook_size), codes_t.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def code_log_likelihood_batch(model: BatchedCodePrior, codes: np.ndarray, device: torch.device) -> np.ndarray:
    # codes: (H, N, U) -> (H, N)
    codes_t = torch.as_tensor(codes, dtype=torch.long, device=device)
    return model.log_likelihood(codes_t).cpu().numpy()
