# Port of REAL_ICLR/validation/OneForAll.py: per-head VQ-AE + GRU-prior ROC-AUC scoring, same seeding and process layout.

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src._vendor.progress import progress


def set_global_determinism(seed: int, strict: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = not strict
    torch.backends.cudnn.allow_tf32 = not strict
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def mix_seed(base: int, a: int, b: int) -> int:
    mask = (1 << 64) - 1
    x = (int(base) ^ (int(a) * 0x9E3779B97F4A7C15)) & mask
    x = (x ^ (int(b) * 0xC2B2AE3D27D4EB4F)) & mask
    return int(x % (2**31 - 1))


@dataclass
class TrainingConfig:
    gpu_ids: Optional[list] = None
    classifiers_per_gpu: int = 32
    epochs: int = 20
    lr_vq: float = 1e-3
    batch_size_vq: int = 32
    num_embeddings: int = 32
    n_features: int = 8
    head_dim: int = 128
    c_loss_scale: float = 1e-3
    lr_gru: float = 1e-3
    batch_size_gru: int = 32
    num_epochs_gru: int = 10
    min_pplx_ratio: float = 0.0
    patience: int = 30
    grad_clip_gru: float = 1.0
    eval_batch_size: int = 512
    data_p: float = 1.0
    seed: int = 42
    strict_determinism: bool = True


def build_mlp(in_dim: int, hidden_dims: Iterable[int], out_dim: int, slope: float = 1e-2) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), nn.LeakyReLU(negative_slope=slope, inplace=True)]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def supervised_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    z = F.normalize(z, dim=-1)
    sim = z @ z.t() / temperature
    labels = labels.view(-1, 1)
    mask = (labels == labels.t()).float()
    self_mask = torch.eye(z.size(0), device=z.device)
    mask = mask * (1 - self_mask)
    log_prob = sim - sim.logsumexp(dim=1, keepdim=True)
    denom = mask.sum(dim=1).clamp_min(1.0)
    pos_log_prob = (mask * log_prob).sum(dim=1) / denom
    return -pos_log_prob.mean()


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, float]:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5
    aupr = float(average_precision_score(y_true, y_score))
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    f1s = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(np.nan_to_num(f1s).max()), roc_auc, aupr


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25,
                 decay: float = 0.99, epsilon: float = 1e-5):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = commitment_cost
        self.decay = decay
        self.eps = epsilon
        self.embed = nn.Embedding(self.K, self.D)
        nn.init.normal_(self.embed.weight)
        self.register_buffer("ema_cluster_size", torch.zeros(self.K))
        self.register_buffer("ema_embed", self.embed.weight.clone())

    def forward(self, x: torch.Tensor):
        flat = x.reshape(-1, self.D)
        dist = flat.pow(2).sum(1, keepdim=True) + self.embed.weight.pow(2).sum(1) - 2 * flat @ self.embed.weight.t()
        idx = torch.argmin(dist, dim=1)
        enc_onehot = F.one_hot(idx, self.K).type_as(flat)
        quant = F.embedding(idx, self.embed.weight).view_as(x)

        if self.training:
            with torch.no_grad():
                self.ema_cluster_size.mul_(self.decay).add_(enc_onehot.sum(0), alpha=1 - self.decay)
                dw = enc_onehot.t() @ flat
                self.ema_embed.mul_(self.decay).add_(dw, alpha=1 - self.decay)
                n = self.ema_cluster_size.sum()
                smoothed = (self.ema_cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embed.weight.copy_(self.ema_embed / smoothed.unsqueeze(1))

        loss = self.beta * F.mse_loss(quant.detach(), x)
        quant = x + (quant - x).detach()
        avg_probs = enc_onehot.float().mean(0).clamp_min(self.eps)
        perplexity = torch.exp(-(avg_probs * avg_probs.log()).sum())
        return quant, loss, perplexity, enc_onehot


class SimVQForLLM(nn.Module):
    def __init__(self, head_size: int = 128, n_features: int = 8, num_embeddings: int = 64,
                 commitment_cost: float = 0.25, decay: float = 0.99, leak_slope: float = 1e-2):
        super().__init__()
        hidden_dims = (head_size,)
        bottleneck_dim = head_size // 2
        if bottleneck_dim % n_features != 0:
            raise ValueError(f"bottleneck_dim={bottleneck_dim} must be divisible by n_features={n_features}")
        self.embedding_dim = bottleneck_dim // n_features
        self.n_features = n_features
        self.num_embeddings = num_embeddings
        self.encoder = build_mlp(head_size, hidden_dims, bottleneck_dim, slope=leak_slope)
        self.decoder = build_mlp(bottleneck_dim, tuple(reversed(hidden_dims)), head_size, slope=leak_slope)
        self.vq = VectorQuantizerEMA(num_embeddings, self.embedding_dim, commitment_cost=commitment_cost, decay=decay)

    def forward(self, x: torch.Tensor):
        z_e = self.encoder(x).view(x.size(0), self.n_features, self.embedding_dim)
        z_q, vq_loss, perplexity, one_hot = self.vq(z_e)
        z_q_flat = z_q.reshape(x.size(0), -1)
        x_hat = self.decoder(z_q_flat) if self.training else None
        return x, x_hat, vq_loss, perplexity, one_hot, z_q_flat


class GRUPrior(nn.Module):
    # Input at position t is code t itself (no shift), exactly as released -- not the autoregressive form of paper Eq. 8.
    def __init__(self, seq_len: int = 16, codebook_size: int = 8, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(codebook_size, hidden_dim)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=num_layers,
                          dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, codebook_size)
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        b = indices.shape[0]
        x = self.token_embedding(indices)
        h0 = torch.zeros(self.num_layers, b, self.hidden_dim, device=indices.device)
        output, _ = self.gru(x, h0)
        return self.output_proj(output)


def train_one_block(block_dataset: torch.Tensor, labels: torch.Tensor, *, epochs: int, lr: float, batch_size: int,
                    num_embeddings: int, n_features: int, head_dim: int, c_loss_scale: float, min_pplx_ratio: float,
                    patience: int, device: torch.device, rng_seed: Optional[int]) -> tuple[SimVQForLLM, bool]:
    gen = None
    if rng_seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(rng_seed)
    loader = DataLoader(TensorDataset(block_dataset, labels), batch_size=batch_size, shuffle=True,
                        pin_memory=device.type == "cuda", num_workers=0, generator=gen, drop_last=False)
    model = SimVQForLLM(head_dim, n_features=n_features, num_embeddings=num_embeddings, commitment_cost=0.25).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    low_ratio_epochs = 0
    for _ in range(epochs):
        model.train()
        perplexity_sum, num_batches = 0.0, 0
        for b_features, b_labels in loader:
            b_features = b_features.to(device, non_blocking=True)
            b_labels = b_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            x, x_recon, vq_loss, perplexity, _, z_q = model(b_features)
            recon_loss = F.mse_loss(x_recon, x)
            c_loss = supervised_contrastive_loss(z_q.view(b_labels.shape[0], -1), b_labels)
            (recon_loss + vq_loss + c_loss_scale * c_loss).backward()
            optimizer.step()
            perplexity_sum += float(perplexity.item())
            num_batches += 1
        if perplexity_sum / max(num_batches, 1) / num_embeddings < min_pplx_ratio:
            low_ratio_epochs += 1
            if low_ratio_epochs > patience:
                return model, True
    return model, False


def train_and_evaluate_prior(dataset: torch.Tensor, neg_dataset: torch.Tensor, n_features: int, codebook_size: int, *,
                             num_epochs: int, batch_size: int, lr: float, device: torch.device, rng_seed: Optional[int],
                             grad_clip: float, eval_batch_size: int) -> tuple[float, float]:
    if len(dataset) == 0 or len(neg_dataset) == 0:
        return 0.0, 0.0
    pos_idx = dataset.argmax(dim=-1)
    neg_idx = neg_dataset.argmax(dim=-1)

    split_gen = dl_gen = None
    if rng_seed is not None:
        split_gen = torch.Generator(device="cpu")
        split_gen.manual_seed((rng_seed + 101) % (2**31 - 1))
        dl_gen = torch.Generator(device="cpu")
        dl_gen.manual_seed((rng_seed + 202) % (2**31 - 1))
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return 0.0, 0.0

    pos_perm = torch.randperm(len(pos_idx), generator=split_gen)
    n_train = max(1, min(int(0.8 * len(pos_idx)), len(pos_idx) - 1))
    pos_train_idx, pos_test_idx = pos_idx[pos_perm[:n_train]], pos_idx[pos_perm[n_train:]]
    neg_perm = torch.randperm(len(neg_idx), generator=split_gen)
    n_train_neg = max(1, min(int(0.8 * len(neg_idx)), len(neg_idx) - 1))
    neg_train_idx, neg_test_idx = neg_idx[neg_perm[:n_train_neg]], neg_idx[neg_perm[n_train_neg:]]
    n_eval = min(len(pos_test_idx), len(neg_test_idx))
    pos_test_idx, neg_test_idx = pos_test_idx[:n_eval], neg_test_idx[:n_eval]

    pin = device.type == "cuda"
    dl_train_pos = DataLoader(TensorDataset(pos_train_idx), batch_size=batch_size, shuffle=True, pin_memory=pin, num_workers=0, generator=dl_gen)
    dl_train_neg = DataLoader(TensorDataset(neg_train_idx), batch_size=batch_size, shuffle=True, pin_memory=pin, num_workers=0, generator=dl_gen)
    dl_pos = DataLoader(TensorDataset(pos_test_idx), batch_size=eval_batch_size, shuffle=False, pin_memory=pin, num_workers=0)
    dl_neg = DataLoader(TensorDataset(neg_test_idx), batch_size=eval_batch_size, shuffle=False, pin_memory=pin, num_workers=0)

    prior_pos = GRUPrior(seq_len=n_features, codebook_size=codebook_size).to(device)
    prior_neg = GRUPrior(seq_len=n_features, codebook_size=codebook_size).to(device)
    optimizer_pos = torch.optim.AdamW(prior_pos.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999))
    optimizer_neg = torch.optim.AdamW(prior_neg.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999))

    def train_epoch(model, optimizer, loader):
        model.train()
        for (tgt,) in loader:
            tgt = tgt.to(device, non_blocking=True)
            b, l = tgt.shape
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(tgt).view(b * l, -1), tgt.reshape(-1))
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

    def score(model, loader):
        model.eval()
        out = []
        with torch.inference_mode():
            for (tgt,) in loader:
                tgt = tgt.to(device, non_blocking=True)
                logp = F.log_softmax(model(tgt), dim=-1).gather(2, tgt.unsqueeze(-1)).squeeze(-1)
                out.append(logp.mean(1).cpu())
        return torch.cat(out).numpy()

    for _ in range(num_epochs):
        train_epoch(prior_pos, optimizer_pos, dl_train_pos)
        train_epoch(prior_neg, optimizer_neg, dl_train_neg)

    pos_score = score(prior_pos, dl_pos) - score(prior_neg, dl_pos)
    neg_score = score(prior_pos, dl_neg) - score(prior_neg, dl_neg)
    y_true = np.concatenate([np.ones_like(pos_score), np.zeros_like(neg_score)])
    _, roc_auc, aupr = compute_metrics(y_true, np.concatenate([pos_score, neg_score]))
    return roc_auc, aupr


def train_single_adaptor(layer: int, head: int, head_activations: np.ndarray, labels: np.ndarray,
                         gpu_id: Optional[int], cfg: TrainingConfig, job_seed: int) -> tuple[tuple[int, int], float]:
    if torch.cuda.is_available() and gpu_id is not None and gpu_id >= 0:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")
    set_global_determinism(job_seed, strict=cfg.strict_determinism)

    acts = torch.as_tensor(head_activations, dtype=torch.float32)
    lbls = torch.as_tensor(labels, dtype=torch.long)
    subsample = 0.0 < cfg.data_p < 1.0
    if subsample:
        gen = torch.Generator(device="cpu")
        gen.manual_seed((job_seed + 11) % (2**31 - 1))
        idx = torch.randperm(acts.shape[0], generator=gen)[: int(acts.shape[0] * cfg.data_p)]
        acts = acts.index_select(0, idx)
        lbls = lbls.index_select(0, idx)
    vq_model, collapsed = train_one_block(
        acts, lbls, epochs=cfg.epochs, lr=cfg.lr_vq, batch_size=cfg.batch_size_vq, num_embeddings=cfg.num_embeddings,
        n_features=cfg.n_features, head_dim=cfg.head_dim, c_loss_scale=cfg.c_loss_scale,
        min_pplx_ratio=cfg.min_pplx_ratio, patience=cfg.patience, device=device, rng_seed=job_seed + 21,
    )
    if collapsed:
        return (layer, head), 0.0

    pos_mask = lbls == 1
    neg_mask = ~pos_mask
    if pos_mask.sum().item() == 0 or neg_mask.sum().item() == 0:
        return (layer, head), 0.0
    with torch.inference_mode():
        vq_model.eval()
        _, _, _, _, pos_onehot, _ = vq_model(acts[pos_mask].to(device, non_blocking=True))
        _, _, _, _, neg_onehot, _ = vq_model(acts[neg_mask].to(device, non_blocking=True))
    pos_codes = pos_onehot.view(-1, vq_model.n_features, vq_model.num_embeddings).cpu()
    neg_codes = neg_onehot.view(-1, vq_model.n_features, vq_model.num_embeddings).cpu()
    if subsample:
        # The release truncates the codes by data_p a second time, after already subsampling the rows.
        pos_codes = pos_codes[: int(pos_codes.shape[0] * cfg.data_p)]
        neg_codes = neg_codes[: int(neg_codes.shape[0] * cfg.data_p)]

    roc_auc, _ = train_and_evaluate_prior(
        pos_codes, neg_codes, vq_model.n_features, vq_model.num_embeddings, num_epochs=cfg.num_epochs_gru,
        batch_size=cfg.batch_size_gru, lr=cfg.lr_gru, device=device, rng_seed=job_seed + 31,
        grad_clip=cfg.grad_clip_gru, eval_batch_size=cfg.eval_batch_size,
    )
    return (layer, head), roc_auc


def _worker_layer_fn(gpu_id: Optional[int], layer: int, acts_layer: np.ndarray, labels: np.ndarray, cfg: TrainingConfig):
    set_global_determinism(mix_seed(cfg.seed, layer, 0), strict=cfg.strict_determinism)
    torch.set_num_threads(1)
    results = []
    for head in range(acts_layer.shape[1]):
        results.append(train_single_adaptor(
            layer, head, acts_layer[:, head, :], labels, gpu_id if torch.cuda.is_available() else None,
            cfg, mix_seed(cfg.seed, layer, head),
        ))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return results


def train_adaptors_parallel_by_layer(layer_jobs, num_layers: int, labels: np.ndarray, cfg: TrainingConfig) -> list:
    # layer_jobs yields (layer, acts_layer (N, H, D)); one spawned worker trains every head of one layer.
    if cfg.gpu_ids is None:
        n_devices = torch.cuda.device_count()
        gpu_ids = list(range(n_devices)) if n_devices > 0 else [None]
    else:
        gpu_ids = cfg.gpu_ids if len(cfg.gpu_ids) > 0 else [None]
    total_workers = max(1, cfg.classifiers_per_gpu * max(1, len([g for g in gpu_ids if g is not None])))
    total_workers = min(total_workers, num_layers)

    results = []
    bar = progress(None, total=num_layers, desc="real: per-head VQ-AE + GRU prior (layers done)", ncols=100)
    with ProcessPoolExecutor(max_workers=total_workers, mp_context=mp.get_context("spawn")) as executor:
        in_flight = {}
        next_gpu_index = 0
        jobs = iter(layer_jobs)

        def submit_more():
            nonlocal next_gpu_index
            for layer, acts_layer in jobs:
                gpu_id = gpu_ids[next_gpu_index % len(gpu_ids)]
                next_gpu_index += 1
                in_flight[executor.submit(_worker_layer_fn, gpu_id, layer, acts_layer, labels, cfg)] = layer
                if len(in_flight) >= total_workers:
                    return

        submit_more()
        while in_flight:
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut)
                results.extend(fut.result())
                bar.update(1)
            submit_more()
    bar.close()
    results.sort(key=lambda kv: (kv[0][0], kv[0][1]))
    return results
