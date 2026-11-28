# QKV-Lens's own method config -- same split as every method under src/
# (src.config.Config for llm/dataset/data_root, this for method params).

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import Config, DEFAULT_CONFIG, _build, _deep_merge
from src.qkv_lens.utils.saliency import COLLAPSE_MODES, SITE_MODES

DEFAULT_DETECTOR_CHECKPOINT = "detectors/llama3.1_8b_truthfulqa/best.pt"


@dataclass
class QkvLensConfig:
    num_heads: int = 48          # K, number of top (layer, head) sites per instance
    alpha: float = 15.0
    num_fold: int = 2
    val_ratio: float = 0.2
    use_center_of_mass: bool = True
    seed: int = 42
    max_new_tokens: int = 50
    judge_model: str = "deepseek/deepseek-v4-pro"
    detector_checkpoint: str = DEFAULT_DETECTOR_CHECKPOINT
    collapse: str = "average"    # "first" | "last" | "average", over generated tokens
    site_mode: str = "o_proj"    # "o_proj" (ITI-comparable) | "qkv" (q_proj.output, Q-only)

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("qkv_lens.num_heads must be >= 1")
        if self.alpha <= 0:
            raise ValueError("qkv_lens.alpha must be > 0")
        if self.num_fold < 2:
            raise ValueError("qkv_lens.num_fold must be >= 2")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("qkv_lens.val_ratio must be in (0, 1)")
        if self.max_new_tokens < 1:
            raise ValueError("qkv_lens.max_new_tokens must be >= 1")
        if self.collapse not in COLLAPSE_MODES:
            raise ValueError(f"qkv_lens.collapse must be one of {COLLAPSE_MODES}, got {self.collapse!r}")
        if self.site_mode not in SITE_MODES:
            raise ValueError(f"qkv_lens.site_mode must be one of {SITE_MODES}, got {self.site_mode!r}")


def load_config(path: str | Path, dataset_config: str | Path | None = None) -> tuple[Config, QkvLensConfig]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    raw: dict = {}
    if DEFAULT_CONFIG.exists() and path.resolve() != DEFAULT_CONFIG.resolve():
        with open(DEFAULT_CONFIG) as f:
            raw = yaml.safe_load(f) or {}

    with open(path) as f:
        raw = _deep_merge(raw, yaml.safe_load(f) or {})

    if dataset_config is not None:
        with open(dataset_config) as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})

    section = raw.pop("qkv_lens", {}) or {}
    known = {f for f in QkvLensConfig.__dataclass_fields__}
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"unknown key(s) in 'qkv_lens': {sorted(unknown)}. Valid: {sorted(known)}")
    qkv_lens_cfg = QkvLensConfig(**dict(section))
    qkv_lens_cfg.validate()

    cfg = _build(raw)
    return cfg, qkv_lens_cfg
