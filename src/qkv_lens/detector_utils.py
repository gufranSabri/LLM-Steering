# Inference-only copy of QKV-Lens's detector (src/models), field loader (src/data/dataset.py) and attribution (src/cam.py); QKV-Lens is never imported.

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Per-head sources a detector reads: o = o_proj input (the per-head attention outputs), q = q_proj output.
# Both are single-channel fields, stored under QKV-Lens's channel name "H".
SOURCES = ("o", "q")
CHANNELS = ("H",)
# Must match QKV-Lens/src/config.py's CANONICAL_N_SEGMENTS_Q, which names both the q and o variants.
_CANONICAL_N_SEGMENTS = {"llama2_7b": 32, "llama3.1_8b_instruct": 32, "qwen2.5_7b": 28, "qwen2.5_7b_instruct": 28}


def variant_dir_name(source: str, pool: str, n_segments: int | None, model_alias: str) -> str:
    # QKV-Lens Config.variant_name() for q/o; n_segments is the config value, null meaning one segment per head.
    parts = [source]
    if pool != "mean":
        parts.append(pool)
    if n_segments is not None and n_segments != _CANONICAL_N_SEGMENTS.get(model_alias):
        parts.append(f"M{n_segments}")
    return "_".join(parts)


DETECTORS_ROOT = Path(os.environ.get("QKV_LENS_DETECTORS_ROOT", "detectors"))
DATA_ROOT = Path(os.environ.get("QKV_STEER_DATA_ROOT", "/scratch/ahmedubc/QKV-Steer-data"))


class FlatMLP(nn.Module):
    def __init__(
        self, n_rows: int, n_segments: int, embed_dim: int = 128,
        dropout: float = 0.0, in_ch: int = 3, use_proj: bool = True,
    ):
        super().__init__()
        in_dim = in_ch * n_rows * n_segments
        self.proj = nn.Linear(in_dim, embed_dim) if use_proj else None
        self.embed_dim = embed_dim if use_proj else in_dim
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (N, in_ch, L, M)
        x = self.drop(x.flatten(1))
        return x if self.proj is None else self.proj(x)


class MaskedAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)
        return (weights * x).sum(dim=1)


class MaskedMeanPool(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(x.dtype) / mask.sum(dim=1, keepdim=True)
        return (weights.unsqueeze(-1) * x).sum(dim=1)


class TemporalEncoder(nn.Module):
    def __init__(
        self, input_dim: int, conv_layers: int = 2, lstm_hidden: int = 128,
        lstm_layers: int = 1, dropout: float = 0.3, use_lstm: bool = True,
        use_attn_pool: bool = True,
    ):
        super().__init__()
        convs = []
        for _ in range(conv_layers):
            convs += [
                nn.Conv1d(input_dim, input_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(input_dim),
                nn.GELU(),
            ]
        self.convs = nn.Sequential(*convs) if convs else None

        self.lstm = None
        self.out_dim = input_dim
        if use_lstm:
            self.lstm = nn.LSTM(
                input_size=input_dim, hidden_size=lstm_hidden, num_layers=lstm_layers,
                batch_first=True, bidirectional=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            self.out_dim = 2 * lstm_hidden
        self.pool = MaskedAttentionPool(self.out_dim) if use_attn_pool else MaskedMeanPool()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any(dim=1).all():
            empty = (~mask.any(dim=1)).nonzero().flatten().tolist()
            raise ValueError(f"batch rows {empty} have an all-False mask (zero real tokens)")

        if self.convs is not None:
            x = x * mask.unsqueeze(-1)
            x = self.convs(x.transpose(1, 2)).transpose(1, 2)
            x = x * mask.unsqueeze(-1)

        if self.lstm is not None:
            lengths = mask.sum(dim=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.lstm(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=mask.shape[1])

        return self.pool(self.drop(x), mask)


class QKVHalluDetector(nn.Module):
    # (B, T, C, L, M) fields + (B, T) mask -> (B,) raw logits.
    def __init__(self, model_cfg: dict, field_shape: tuple[int, int], in_ch: int):
        super().__init__()
        n_rows, n_segments = field_shape
        self.backbone = FlatMLP(
            n_rows=n_rows, n_segments=n_segments, embed_dim=model_cfg["embed_dim"],
            dropout=model_cfg["dropout"], in_ch=in_ch, use_proj=model_cfg["use_proj"],
        )
        self.temporal = TemporalEncoder(
            input_dim=self.backbone.embed_dim, conv_layers=model_cfg["conv1d_layers"],
            lstm_hidden=model_cfg["lstm_hidden"], lstm_layers=model_cfg["lstm_layers"],
            dropout=model_cfg["dropout"], use_lstm=model_cfg["use_lstm"],
            use_attn_pool=model_cfg["use_attn_pool"],
        )
        head_in = self.temporal.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_in), nn.Dropout(model_cfg["dropout"]), nn.Linear(head_in, 1),
        )
        self.in_ch = in_ch

    def encode_tokens(self, images: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        flat = images.reshape(b * t, c, h, w)
        emb = self.backbone(flat)
        return emb.reshape(b, t, -1)

    def forward(self, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        combined = self.temporal(self.encode_tokens(images), mask)
        return self.head(combined).squeeze(-1)


@dataclass
class LoadedDetector:
    model: QKVHalluDetector
    stats: dict
    n_segments: int
    geometry: dict
    device: torch.device
    source: str


def question_of(record: dict) -> int:
    # QKV-Lens/src/utils/splits.py question_of: a teacher-forced dataset holds several answers per question.
    return record.get("question_idx", record["idx"])


def detector_run_name(model_alias: str, dataset_name: str, source: str, fold_i: int, holdout: str) -> str:
    return f"{model_alias}_{dataset_name}_{source}_fold{fold_i}_{holdout}"


def detector_data_root(detector: "LoadedDetector", model_alias: str, dataset_name: str) -> Path:
    # The extracted field this detector trained on (QKV-Lens Config.dataset_dir_for).
    geom = detector.geometry
    return DATA_ROOT / dataset_name / model_alias / variant_dir_name(detector.source, geom.get("pool", "mean"), geom.get("n_segments"), model_alias)


QKV_LENS_ROOT = Path(os.environ.get("QKV_LENS_TRAINING_ROOT", "QKV-Lens"))


def ensure_detector_trained(model_alias: str, dataset_name: str, source: str, fold_i: int, holdout: str, fold_split: Path) -> None:
    # Extracts (if missing), trains and tests the source detector fold_i via QKV-Lens/detector.py subprocesses, on fold_split's folds[fold_i] minus heldout[fold_i].
    if source not in SOURCES:
        raise ValueError(f"detector source must be one of {SOURCES}, got {source!r}")
    qkv_run_name = detector_run_name(model_alias, dataset_name, source, fold_i, holdout)
    run_dir = DETECTORS_ROOT / qkv_run_name
    if (run_dir / "best.pt").exists():
        return

    print(f"qkv_lens: no detector at {run_dir}, training it now (QKV-Lens/detector.py)")
    fold_split = Path(fold_split).resolve()
    config = QKV_LENS_ROOT / "configs" / dataset_name / f"{model_alias}.yaml"
    if not config.exists():
        raise FileNotFoundError(
            f"no QKV-Lens config at {config} -- can't auto-train a detector for "
            f"model_alias={model_alias!r}. Train manually or add that config."
        )

    base_cmd = [sys.executable, "detector.py", "--config", str(config.resolve()), "--set", f"extract.source={source}"]
    subprocess.run([*base_cmd, "extract"], cwd=QKV_LENS_ROOT, check=True)
    train_cmd = [
        *base_cmd, "train",
        "--run-name", qkv_run_name, "--fold-split", str(fold_split), "--fold", str(fold_i),
    ]
    subprocess.run(train_cmd, cwd=QKV_LENS_ROOT, check=True)

    other_fold = 1 - fold_i
    test_cmd = [
        *base_cmd, "test",
        "--checkpoint", f"runs/{qkv_run_name}/best.pt", "--dataset", dataset_name,
        "--fold-split", str(fold_split), "--fold", str(other_fold),
    ]
    subprocess.run(test_cmd, cwd=QKV_LENS_ROOT, check=True)

    qkv_run_dir = QKV_LENS_ROOT / "runs" / qkv_run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in qkv_run_dir.iterdir():
        # Skips QKV-Lens's code/ snapshot directory.
        if f.is_dir():
            continue
        shutil.copy2(f, run_dir / f.name)
    print(f"qkv_lens: trained and promoted detector to {run_dir}")


def detector_fingerprint(model_alias: str, dataset_name: str, source: str, fold_i: int, holdout: str) -> str:
    # Content hash of the checkpoint, so caches keyed on it go stale when a detector is retrained under the same name.
    digest = hashlib.sha256()
    with open(DETECTORS_ROOT / detector_run_name(model_alias, dataset_name, source, fold_i, holdout) / "best.pt", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def load_detector_from_dir(run_dir: Path, device: torch.device | None = None) -> LoadedDetector:
    from src._vendor.seed import pick_device

    device = device or pick_device()
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"no trained detector at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = json.loads((run_dir / "config.json").read_text())
    source = cfg_dict["extract"]["source"]
    if source not in SOURCES or cfg_dict["model"]["keep_channels"] is not None:
        raise ValueError(f"{run_dir} is a {source!r} detector; qkv_lens only reads per-head {SOURCES} fields")

    field_shape = ckpt["field_shape"]
    in_ch = ckpt["in_ch"]
    model = QKVHalluDetector(cfg_dict["model"], field_shape=field_shape, in_ch=in_ch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    return LoadedDetector(
        model=model,
        stats=ckpt["stats"],
        n_segments=field_shape[1],
        geometry=cfg_dict["extract"],
        device=device,
        source=source,
    )


def load_detector(model_alias: str, dataset_name: str, source: str, fold_i: int, holdout: str,
                  device: torch.device | None = None) -> LoadedDetector:
    # fold_i is the fold the detector trained on; steering fold i uses detector 1-i.
    run_dir = DETECTORS_ROOT / detector_run_name(model_alias, dataset_name, source, fold_i, holdout)
    if not (run_dir / "best.pt").exists():
        raise FileNotFoundError(
            f"no trained detector at {run_dir / 'best.pt'}. Train it first via "
            f"QKV-Lens/train_truthfulqa_folds.sh (per-fold detectors; see its "
            f"--fold-split support) and promote QKV-Lens/runs/{run_dir.name}/ "
            f"to {run_dir}, or set QKV_LENS_DETECTORS_ROOT."
        )
    return load_detector_from_dir(run_dir, device=device)


def _normalize(field: torch.Tensor, stats: dict) -> torch.Tensor:
    # field: (T, L, M, 1), standardised with the detector's training stats.
    mean = torch.tensor([stats[c]["mean"] for c in CHANNELS], dtype=field.dtype).view(1, 1, 1, len(CHANNELS))
    std = torch.tensor([stats[c]["std"] for c in CHANNELS], dtype=field.dtype).view(1, 1, 1, len(CHANNELS))
    return (field - mean) / std.clamp(min=1e-6)


def load_examples(
    model_alias: str, dataset_name: str, detector: LoadedDetector, n_examples: int,
    question_idxs, seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    # Up to n_examples normalized (images (T, C, L, M), mask, label) from the detector's own extracted field, among question_idxs (QKV-Lens numbering).
    root = detector_data_root(detector, model_alias, dataset_name)
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"no extracted field at {root}. Run `python detector.py extract` "
            f"in QKV-Lens/ for this model/dataset first, or set QKV_STEER_DATA_ROOT."
        )

    records = []
    with open(manifest_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    records = [r for r in records if r.get("label", -1) in (0, 1) and r.get("n_tokens", 0) > 0]

    allowed = {int(i) for i in question_idxs}
    held_out = [r for r in records if question_of(r) in allowed]

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(held_out), size=min(n_examples, len(held_out)), replace=False)

    out = []
    for i in chosen:
        rec = held_out[int(i)]
        arr = np.load(root / rec["dir"] / "tokens.npy")
        field = torch.from_numpy(np.ascontiguousarray(arr)).float()
        field = field[1:]  # drops the prompt row
        field = _normalize(field, detector.stats)
        images = field.permute(0, 3, 1, 2).contiguous()
        mask = torch.ones(images.shape[0], dtype=torch.bool)
        out.append((images, mask, int(rec["label"])))
    return out


def attribution_field(
    detector: LoadedDetector, images: torch.Tensor, mask: torch.Tensor, n_steps: int = 32, token_pool: str = "mean",
) -> torch.Tensor:
    # (L, M) |IG| attribution pooled over tokens; the all-zeros baseline is the standardized mean, as in QKV-Lens/src/cam.py.
    if token_pool not in ("mean", "max"):
        raise ValueError(f"token_pool must be 'mean' or 'max', got {token_pool!r}")
    model, device = detector.model, detector.device
    images = images.unsqueeze(0).to(device)
    mask_b = mask.unsqueeze(0).to(device)

    base = torch.zeros_like(images)
    diff = images - base
    alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps, device=device)

    # enable_grad: callers may run inside torch.no_grad (the protocol's scoring loops route through here).
    grad_sum = torch.zeros_like(images)
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        for alpha in alphas:
            interpolated = (base + alpha * diff).clone().requires_grad_(True)
            logit = model(interpolated, mask_b)
            model.zero_grad(set_to_none=True)
            logit.sum().backward()
            grad_sum += interpolated.grad.detach()

    avg_grad = grad_sum / n_steps
    attribution = (diff * avg_grad).squeeze(0)
    attribution = attribution[mask].abs().mean(dim=1)
    if token_pool == "max":
        return attribution.max(dim=0).values.detach().cpu()
    return attribution.mean(dim=0).detach().cpu()


def signed_gradient_field(detector: LoadedDetector, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # (L, M) signed gradient of the detector logit at the input itself (no baseline), averaged over tokens.
    model, device = detector.model, detector.device
    images_b = images.unsqueeze(0).to(device).clone().requires_grad_(True)
    mask_b = mask.unsqueeze(0).to(device)

    # cuDNN's RNN backward needs a training-mode forward, so cuDNN is off for this eval-mode BiLSTM.
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        logit = model(images_b, mask_b)
        model.zero_grad(set_to_none=True)
        logit.sum().backward()

    grad = images_b.grad.detach().squeeze(0)[mask]
    return grad.mean(dim=(0, 1)).detach().cpu()
