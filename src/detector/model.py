# The readers compared: QKV-Lens's detector (QKV-Lens/src/models, as src/qkv_lens ported it), a linear probe, and a text-only baseline.

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.detector.metrics import auroc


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
        # fields: (B, T, site, layer, head), mask: (B, T), True = real token; logit 1 = wrong or hallucinated.
        keep = mask.unsqueeze(-1)
        x = self.project(self.field_drop(fields.flatten(2))) * keep
        for conv in self.convs:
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
    values = torch.cat([f.double().transpose(0, 1).flatten(1) for f in fields], dim=1)
    return values.mean(1).float().view(-1, 1, 1), values.std(1, correction=0).clamp(min=1e-6).float().view(-1, 1, 1)


@torch.no_grad()
def predict(model: Detector, fields: list[torch.Tensor], device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    if not fields:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([model(*collate(fields[i : i + batch_size], device)).cpu().numpy() for i in range(0, len(fields), batch_size)])


def train_detector(train: list[torch.Tensor], train_labels: list[int], stop: list[torch.Tensor], stop_labels: list[int], m, seed: int, device,
                   init: dict | None = None) -> tuple[Detector, float]:
    # Expects standardised fields; keeps the epoch with the best AUROC on the stop set. init: a state to continue from.
    torch.manual_seed(seed)
    model = Detector(tuple(train[0].shape[1:]), m.embed_dim, m.lstm_hidden, m.dropout).to(device)
    if init is not None:
        model.load_state_dict(init)
    projection = list(model.project.parameters())
    rest = [p for name, p in model.named_parameters() if not name.startswith("project.")]
    optimizer = torch.optim.AdamW([{"params": projection, "lr": m.lr * m.projection_lr_scale}, {"params": rest, "lr": m.lr}], weight_decay=m.weight_decay)
    span = max(1, m.epochs - m.lr_decay_start)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0 if e < m.lr_decay_start else max(0.0, 1.0 - (e - m.lr_decay_start) / span))
    labels = torch.tensor(train_labels, dtype=torch.float32, device=device)
    pos_weight = (len(labels) - labels.sum()) / labels.sum().clamp(min=1)
    rng = np.random.default_rng(seed)
    best, best_state, stale = -1.0, None, 0
    for _ in range(m.epochs):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), m.batch_size):
            idx = order[start : start + m.batch_size]
            if len(idx) == 1:
                continue  # BatchNorm needs more than one answer
            loss = F.binary_cross_entropy_with_logits(model(*collate([train[i] for i in idx], device)), labels[idx], pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        score = auroc(stop_labels, predict(model, stop, device))
        if best_state is None or score > best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= m.patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best


def fit_probe(x_train: np.ndarray, y_train: list[int], x_stop: np.ndarray, y_stop: list[int], cs: list[float]):
    # L2 logistic regression on standardised features; returns (model, C, stop AUROC) for the C with the best stop AUROC.
    best = None
    for c in cs:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000)).fit(x_train, y_train)
        score = auroc(y_stop, model.decision_function(x_stop))
        if best is None or score > best[2]:
            best = (model, c, score)
    return best


def fit_text(texts_train: list[str], y_train: list[int], texts_stop: list[str], y_stop: list[int], cs: list[float]):
    # Word 1-2 gram TF-IDF of the answer text alone, then the same logistic regression.
    best = None
    for c in cs:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                              LogisticRegression(C=c, class_weight="balanced", max_iter=3000)).fit(texts_train, y_train)
        score = auroc(y_stop, model.decision_function(texts_stop))
        if best is None or score > best[2]:
            best = (model, c, score)
    return best
