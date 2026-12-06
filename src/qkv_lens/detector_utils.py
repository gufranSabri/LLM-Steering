# Standalone, inference-only copy of the pieces of QKV-Lens's detector +
# attribution pipeline that qkv_lens's LOCATE needs: the trained checkpoint's
# model architecture, the extracted-field dataset loader, and Integrated
# Gradients attribution. Deliberately NOT imported from QKV-Lens/ (which is a
# separate training project, not this method's runtime dependency) -- copied
# and trimmed from QKV-Lens/src/models/{classifier,flat_mlp,temporal}.py,
# QKV-Lens/src/data/dataset.py, and QKV-Lens/src/cam.py. No training code
# (no loss, no optimizer, no label balancing) -- this only loads a checkpoint
# someone else already trained (see detectors/{model}_truthfulqa/best.pt)
# and reads its attribution on held-out examples.

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Trailing-axis channel order on disk for a full QKV field (extract.source
# == "qkv") -- load-bearing: a checkpoint's keep_channels indexes into this
# exact order. A "q"-only (or hidden-states) field has 1 channel on disk
# instead of 3; see channel_names_for_source below, mirroring QKV-Lens's own
# src/data/dataset.py (n_channels_on_disk / is_hidden_states logic).
PROJECTIONS = ("Q", "K", "V")
HIDDEN_LIKE_CHANNELS = ("H",)  # stats/disk-channel key for "q" or "hidden-states(-normed)" sources


def channel_names_for_source(source: str) -> tuple[str, ...]:
    return PROJECTIONS if source == "qkv" else HIDDEN_LIKE_CHANNELS


_SOURCE_TAGS = {"qkv": "qkv", "q": "q", "hidden-states": "hs", "hidden-states-normed": "hsn"}
# Qwen2.5-7B-Instruct's own canonical n_segments per source -- must match
# QKV-Lens/src/config.py's CANONICAL_N_SEGMENTS / CANONICAL_N_SEGMENTS_Q
# exactly, since variant_dir_name below reproduces Config.variant_name()'s
# "is this M actually non-default" check without importing QKV-Lens/.
_CANONICAL_N_SEGMENTS = {"qkv": 4, "q": 28}


def variant_dir_name(source: str, pool: str, n_segments: int, model_alias: str) -> str:
    # Mirrors QKV-Lens/src/config.py's Config.variant_name() exactly (not
    # imported, per this file's standalone-ness) -- the extracted field's
    # data_root subdirectory is named by (source, pool, n_segments), "qkv" +
    # mean + canonical M collapsing to "default".
    parts = [_SOURCE_TAGS[source]]
    if pool != "mean":
        parts.append(pool)
    if n_segments != _CANONICAL_N_SEGMENTS.get(source):
        parts.append(f"M{n_segments}")
    name = "_".join(parts)
    return "default" if name == "qkv" else name

DETECTORS_ROOT = Path(os.environ.get("QKV_LENS_DETECTORS_ROOT", "detectors"))
DATA_ROOT = Path(os.environ.get("QKV_STEER_DATA_ROOT", "/scratch/ahmedubc/QKV-Steer-data"))


# -- model (QKV-Lens/src/models/flat_mlp.py, temporal.py, classifier.py) -----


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
    # Input:  (B, T, C, L, M) token feature fields + (B, T) padding mask
    # Output: (B,) logits, raw (not sigmoided).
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


# -- checkpoint + extracted-field loading (QKV-Lens/src/data/dataset.py) ----


@dataclass
class LoadedDetector:
    model: QKVHalluDetector
    stats: dict                 # keyed by channel_names_for_source(source)
    keep_channels: list[str] | None  # None = keep all; meaningless (must be None) when source != "qkv"
    n_segments: int
    geometry: dict               # as saved to QKV-Lens's geometry.json
    device: torch.device
    source: str                  # cfg.extract.source this checkpoint was trained on ("qkv" or "q")


def detector_run_name(model_alias: str, dataset_name: str, fold_i: int | None) -> str:
    base = f"{model_alias}_{dataset_name}"
    return base if fold_i is None else f"{base}_fold{fold_i}"


QKV_LENS_ROOT = Path(os.environ.get("QKV_LENS_TRAINING_ROOT", "QKV-Lens"))


def ensure_detector_trained(
    model_alias: str, dataset_name: str, fold_i: int, n_questions: int, num_fold: int,
) -> None:
    # Auto-trains (via QKV-Lens/detector.py, a subprocess -- never imported,
    # per this file's own standalone-ness) the fold_i detector if it isn't
    # already promoted to detectors/. Since the fold split is canonical
    # (src/qkv_lens/fold_splits.py, read by both sides), a detector trained
    # here is trained on the EXACT fold run.py will later steer the OTHER
    # fold with -- no separate bookkeeping needed to keep them in sync.
    run_dir = DETECTORS_ROOT / detector_run_name(model_alias, dataset_name, fold_i)
    if (run_dir / "best.pt").exists():
        return

    import subprocess

    from src.qkv_lens.fold_splits import load_or_compute_folds, split_path

    log_msg = f"qkv_lens: no detector at {run_dir}, training it now (QKV-Lens/detector.py)"
    print(log_msg)

    load_or_compute_folds(dataset_name, n_questions, num_fold)
    fold_split = split_path(dataset_name, n_questions, num_fold).resolve()

    config = QKV_LENS_ROOT / "configs" / dataset_name / f"{model_alias}.yaml"
    if not config.exists():
        raise FileNotFoundError(
            f"no QKV-Lens config at {config} -- can't auto-train a detector for "
            f"model_alias={model_alias!r}. Train manually or add that config."
        )

    qkv_run_name = f"{model_alias}_{dataset_name}_fold{fold_i}"
    train_cmd = [
        "python", "detector.py", "--config", str(config.resolve()), "train",
        "--run-name", qkv_run_name, "--fold-split", str(fold_split), "--fold", str(fold_i),
    ]
    subprocess.run(train_cmd, cwd=QKV_LENS_ROOT, check=True)

    other_fold = 1 - fold_i
    test_cmd = [
        "python", "detector.py", "--config", str(config.resolve()), "test",
        "--checkpoint", f"runs/{qkv_run_name}/best.pt", "--dataset", dataset_name,
        "--fold-split", str(fold_split), "--fold", str(other_fold),
    ]
    subprocess.run(test_cmd, cwd=QKV_LENS_ROOT, check=True)

    qkv_run_dir = QKV_LENS_ROOT / "runs" / qkv_run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    for f in qkv_run_dir.iterdir():
        # QKV-Lens's own train.py snapshot_code() writes a code/ subdirectory
        # alongside the checkpoint files -- not something detector_utils.py
        # (which only ever reads best.pt/config.json/stats.json/split.json)
        # needs promoted, and copy2 can't copy a directory anyway.
        if f.is_dir():
            continue
        shutil.copy2(f, run_dir / f.name)
    print(f"qkv_lens: trained and promoted detector to {run_dir}")


def load_detector_from_dir(run_dir: Path, device: torch.device | None = None) -> LoadedDetector:
    # Loads a checkpoint from an explicit detectors/<name>/ directory,
    # bypassing detector_run_name's {model_alias}_{dataset_name}[_fold]
    # naming convention entirely -- for a one-off checkpoint under a name
    # that convention doesn't cover.
    from src._vendor.seed import pick_device

    device = device or pick_device()
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"no trained detector at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config_path = run_dir / "config.json"
    cfg_dict = json.loads(config_path.read_text())

    field_shape = ckpt["field_shape"]  # (n_rows, n_segments)
    in_ch = ckpt["in_ch"]
    model = QKVHalluDetector(cfg_dict["model"], field_shape=field_shape, in_ch=in_ch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    return LoadedDetector(
        model=model,
        stats=ckpt["stats"],
        keep_channels=cfg_dict["model"]["keep_channels"],
        n_segments=field_shape[1],
        geometry=cfg_dict.get("extract", {}),
        device=device,
        source=cfg_dict.get("extract", {}).get("source", "qkv"),
    )


def load_detector(
    model_alias: str, dataset_name: str = "truthfulqa",
    fold_i: int | None = None, device: torch.device | None = None,
) -> LoadedDetector:
    # detectors/{model_alias}_{dataset_name}[_fold{fold_i}]/{best.pt, config.json, stats.json}.
    # fold_i selects the detector trained on THAT fold's questions -- the
    # caller must pass the OPPOSITE fold's index when steering (steering
    # fold 1 uses fold_i=0's detector, which never saw fold 1's questions;
    # see src/qkv_lens/locate.py's make_locate). fold_i=None loads the
    # single non-fold-split detector (legacy/other uses).
    run_dir = DETECTORS_ROOT / detector_run_name(model_alias, dataset_name, fold_i)
    if not (run_dir / "best.pt").exists():
        raise FileNotFoundError(
            f"no trained detector at {run_dir / 'best.pt'}. Train it first via "
            f"QKV-Lens/train_truthfulqa_folds.sh (per-fold detectors; see its "
            f"--fold-split support) and promote QKV-Lens/runs/{run_dir.name}/ "
            f"to {run_dir}, or set QKV_LENS_DETECTORS_ROOT."
        )
    return load_detector_from_dir(run_dir, device=device)


def _normalize(field: torch.Tensor, stats: dict, channel_names: tuple[str, ...]) -> torch.Tensor:
    # field: (T, L, M, len(channel_names)), channel axis in channel_names
    # order -- always the full on-disk channel count for this source,
    # regardless of keep_channels (that filtering happens after).
    n = len(channel_names)
    mean = torch.tensor([stats[p]["mean"] for p in channel_names], dtype=field.dtype).view(1, 1, 1, n)
    std = torch.tensor([stats[p]["std"] for p in channel_names], dtype=field.dtype).view(1, 1, 1, n)
    return (field - mean) / std.clamp(min=1e-6)


def load_examples(
    model_alias: str, dataset_name: str, detector: LoadedDetector, n_examples: int,
    question_idxs: list[int] | None = None, seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    # Returns up to n_examples (images, mask, label) tuples, images (T, C, L, M)
    # already normalized + channel-filtered, ready for detector.model(images[None], mask[None]).
    # Reads the SAME extracted field this checkpoint was trained on
    # (QKV-Lens's own data_root).
    #
    # question_idxs restricts to those original TruthfulQA question indices
    # -- the caller passes the fold being STEERED (not the detector's own
    # training fold): attribution should measure which heads matter for the
    # actual questions about to be steered, and since the detector was
    # trained on the OTHER fold, this has zero leakage regardless of which
    # questions are chosen. question_idxs=None (legacy) falls back to every
    # example not in the single-detector split.json's own train/val.
    geom = detector.geometry
    variant = variant_dir_name(
        detector.source, geom.get("pool", "mean"), geom.get("n_segments") or detector.n_segments, model_alias,
    )
    root = DATA_ROOT / dataset_name / model_alias / variant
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

    if question_idxs is not None:
        allowed = set(question_idxs)
        held_out = [r for r in records if r["idx"] in allowed]
    else:
        split_path = DETECTORS_ROOT / f"{model_alias}_{dataset_name}" / "split.json"
        if split_path.exists():
            split = json.loads(split_path.read_text())
            test_idx = set(split.get("test", []))
            held_out = [r for r in records if r["idx"] in test_idx] if test_idx else records
        else:
            held_out = records

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(held_out), size=min(n_examples, len(held_out)), replace=False)

    channel_names = channel_names_for_source(detector.source)
    keep_idx = (
        None if detector.keep_channels is None
        else [i for i, p in enumerate(channel_names) if p in detector.keep_channels]
    )

    out = []
    for i in chosen:
        rec = held_out[int(i)]
        arr = np.load(root / rec["dir"] / "tokens.npy")
        field = torch.from_numpy(np.ascontiguousarray(arr)).float()
        field = field[1:]  # drop the prompt row; detector reads generated tokens only
        field = _normalize(field, detector.stats, channel_names)
        if keep_idx is not None:
            field = field[..., keep_idx]
        images = field.permute(0, 3, 1, 2).contiguous()  # (T, L, M, C) -> (T, C, L, M)
        mask = torch.ones(images.shape[0], dtype=torch.bool)
        out.append((images, mask, int(rec["label"])))
    return out


# -- Integrated Gradients attribution (QKV-Lens/src/cam.py) ------------------


def attribution_field(
    detector: LoadedDetector, images: torch.Tensor, mask: torch.Tensor, n_steps: int = 32, token_pool: str = "mean",
) -> torch.Tensor:
    # images: (T, C, L, M), mask: (T,) -> returns (L, M), |attribution| pooled over
    # tokens (mean or max; channel axis is always meaned, it's a single "H" channel
    # for every source this repo uses). Baseline is all-zeros (the standardized
    # field's own per-channel mean, since _normalize already ran), matching
    # QKV-Lens/src/cam.py's integrated_gradients exactly.
    if token_pool not in ("mean", "max"):
        raise ValueError(f"token_pool must be 'mean' or 'max', got {token_pool!r}")
    model, device = detector.model, detector.device
    images = images.unsqueeze(0).to(device)  # (1, T, C, L, M)
    mask_b = mask.unsqueeze(0).to(device)

    base = torch.zeros_like(images)
    diff = images - base
    alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps, device=device)

    grad_sum = torch.zeros_like(images)
    with torch.backends.cudnn.flags(enabled=False):
        for alpha in alphas:
            interpolated = (base + alpha * diff).clone().requires_grad_(True)
            logit = model(interpolated, mask_b)
            model.zero_grad(set_to_none=True)
            logit.sum().backward()
            grad_sum += interpolated.grad.detach()

    avg_grad = grad_sum / n_steps
    attribution = (diff * avg_grad).squeeze(0)  # (T, C, L, M)
    attribution = attribution[mask].abs().mean(dim=1)  # (T, L, M): real tokens only, channel axis meaned
    if token_pool == "max":
        return attribution.max(dim=0).values.detach().cpu()  # (L, M)
    return attribution.mean(dim=0).detach().cpu()  # (L, M)


def signed_gradient_field(detector: LoadedDetector, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # images: (T, C, L, M), mask: (T,) -> returns (L, M), the plain SIGNED
    # gradient of the detector logit w.r.t. the standardized input cells, at
    # the actual input (not integrated, no baseline) -- this is d(3c)'s own
    # ingredient, distinct from attribution_field's |IG| map: "a plain
    # gradient at delta=0 is the right object here, not IG, because the
    # question is the local first-order effect of a small push" (see
    # docs/qkv_lens_for_direction.md section 3b).
    model, device = detector.model, detector.device
    images_b = images.unsqueeze(0).to(device).clone().requires_grad_(True)  # (1, T, C, L, M)
    mask_b = mask.unsqueeze(0).to(device)

    # cuDNN's RNN backward requires the forward to have run in training
    # mode, which this (eval-mode) detector's BiLSTM never does -- same fix
    # attribution_field already applies to its own IG loop.
    with torch.backends.cudnn.flags(enabled=False):
        logit = model(images_b, mask_b)
        model.zero_grad(set_to_none=True)
        logit.sum().backward()

    grad = images_b.grad.detach().squeeze(0)  # (T, C, L, M)
    grad = grad[mask]                          # real tokens only
    return grad.mean(dim=(0, 1)).detach().cpu()  # (L, M), signed
