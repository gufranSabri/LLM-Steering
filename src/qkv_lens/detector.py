# QKV-Lens's detector (QKV-Lens/src/models): flatten + linear per token -> Conv1d x2 -> BiLSTM -> attention pool -> one logit, 1 = wrong answer.

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class Detector(nn.Module):
    def __init__(self, field_shape: tuple[int, int, int], embed_dim: int, lstm_hidden: int, dropout: float):
        super().__init__()
        self.field_drop = nn.Dropout(dropout)
        self.project = nn.Linear(int(np.prod(field_shape)), embed_dim)
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1), nn.BatchNorm1d(embed_dim), nn.GELU()) for _ in range(2)
        ])
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.score = nn.Linear(2 * lstm_hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * lstm_hidden), nn.Dropout(dropout), nn.Linear(2 * lstm_hidden, 1))

    def forward(self, fields: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # fields: (B, T, site, layer, segment), mask: (B, T), True = real token
        keep = mask.unsqueeze(-1)
        x = self.project(self.field_drop(fields.flatten(2))) * keep
        for conv in self.convs:
            # QKV-Lens masks only after the last one, so there the padding, and with it the rest of the batch, reaches an answer's last token.
            x = conv(x.transpose(1, 2)).transpose(1, 2) * keep
        packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        x, _ = nn.utils.rnn.pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=mask.shape[1])
        x = self.drop(x)
        attention = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf")).softmax(1)
        return self.head((attention.unsqueeze(-1) * x).sum(1)).squeeze(-1)


def collate(fields: list[torch.Tensor], device) -> tuple[torch.Tensor, torch.Tensor]:
    padded = nn.utils.rnn.pad_sequence([f.float() for f in fields], batch_first=True).to(device)
    lengths = torch.tensor([len(f) for f in fields], device=device)
    return padded, torch.arange(padded.shape[1], device=device)[None] < lengths[:, None]


def site_scaling(fields: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    # One mean and std per site, as QKV-Lens standardises each projection.
    values = torch.cat([f.double().transpose(0, 1).flatten(1) for f in fields], dim=1)
    return values.mean(1).float().view(-1, 1, 1), values.std(1, correction=0).clamp(min=1e-6).float().view(-1, 1, 1)


def auroc(labels, scores) -> float:
    return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else float("nan")


@torch.no_grad()
def predict(model: Detector, fields: list[torch.Tensor], device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    return np.concatenate([model(*collate(fields[i : i + batch_size], device)).cpu().numpy() for i in range(0, len(fields), batch_size)])


def train_detector(train: list[torch.Tensor], train_labels: list[int], val: list[torch.Tensor], val_labels: list[int], m, seed: int, device) -> Detector:
    # Expects standardised fields. Keeps the epoch with the best validation AUROC.
    torch.manual_seed(seed)
    model = Detector(tuple(train[0].shape[1:]), m.embed_dim, m.lstm_hidden, m.dropout).to(device)
    projection = list(model.project.parameters())
    rest = [p for name, p in model.named_parameters() if not name.startswith("project.")]
    optimizer = torch.optim.AdamW([{"params": projection, "lr": m.detector_lr * m.projection_lr_scale}, {"params": rest, "lr": m.detector_lr}],
                                  weight_decay=m.weight_decay)
    span = max(1, m.detector_epochs - m.lr_decay_start)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0 if e < m.lr_decay_start else max(0.0, 1.0 - (e - m.lr_decay_start) / span))
    labels = torch.tensor(train_labels, dtype=torch.float32, device=device)
    pos_weight = (len(labels) - labels.sum()) / labels.sum()
    rng = np.random.default_rng(seed)
    best, best_state, stale = -1.0, None, 0
    for _ in range(m.detector_epochs):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), m.detector_batch_size):
            idx = order[start : start + m.detector_batch_size]
            if len(idx) == 1:
                continue  # BatchNorm needs more than one answer
            loss = F.binary_cross_entropy_with_logits(model(*collate([train[i] for i in idx], device)), labels[idx], pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        score = auroc(val_labels, predict(model, val, device))
        if best_state is None or score > best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= m.patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def token_attribution(model: Detector, fields: list[torch.Tensor], steps: int, device, batch_size: int = 32) -> list[np.ndarray]:
    # Integrated Gradients from the all-zero field (QKV-Lens/src/cam.py), summed over layers and segments: (tokens, sites), positive = towards wrong.
    model.eval()
    model.lstm.train()  # cudnn only runs an LSTM's backward pass in train mode; this one has no dropout, so nothing else changes
    out = []
    for start in range(0, len(fields), batch_size):
        batch = fields[start : start + batch_size]
        x, mask = collate(batch, device)
        gradients = torch.zeros_like(x)
        for step in range(1, steps + 1):
            point = (x * step / steps).requires_grad_(True)
            gradients += torch.autograd.grad(model(point, mask).sum(), point)[0]
        blame = (x * gradients / steps).sum((-1, -2)).cpu().numpy()
        out += [b[: len(f)] for b, f in zip(blame, batch)]
    model.eval()
    return out
