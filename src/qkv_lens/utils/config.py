# qkv_lens's own method config -- loaded separately from src.config.Config.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import Config, DatasetConfig, DEFAULT_CONFIG, LLMConfig, _build, _deep_merge


@dataclass
class QkvLensConfig:
    num_heads: int = 48
    alpha: float = 15.0
    num_fold: int = 2
    val_ratio: float = 0.2
    seed: int = 42
    max_new_tokens: int = 50
    judge_backend: str = "ollama"  # "ollama" | "novita"
    judge_model: str = "qwen3.8:27b"
    attribution_n_examples: int = 100  # held-out QKV-Lens examples IG attribution runs over
    batch_size: int = 16  # STEER generation batch size; lower if the GPU OOMs
    direction_n_clusters: int = 2  # DIRECTION's own k-means cluster count (which push vector); 1 = one global push
    locate_n_clusters: int = 1  # LOCATE's own, independent k-means cluster count (which head set); 1 = today's single global head set -- see docs/locate_overlap_analysis.md
    locate_token_pool: str = "mean"  # "mean" | "max" -- pools one example's own per-token |IG| into its (L, M) map
    locate_example_pool: str = "mean"  # "mean" | "max" -- pools the per-example (L, M) maps into LOCATE's final head scores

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
        if self.judge_backend not in ("ollama", "novita"):
            raise ValueError(f"qkv_lens.judge_backend must be 'ollama' or 'novita', got {self.judge_backend!r}")
        if self.attribution_n_examples < 1:
            raise ValueError("qkv_lens.attribution_n_examples must be >= 1")
        if self.batch_size < 1:
            raise ValueError("qkv_lens.batch_size must be >= 1")
        if self.direction_n_clusters < 1:
            raise ValueError("qkv_lens.direction_n_clusters must be >= 1")
        if self.locate_n_clusters < 1:
            raise ValueError("qkv_lens.locate_n_clusters must be >= 1")
        if self.locate_token_pool not in ("mean", "max"):
            raise ValueError(f"qkv_lens.locate_token_pool must be 'mean' or 'max', got {self.locate_token_pool!r}")
        if self.locate_example_pool not in ("mean", "max"):
            raise ValueError(f"qkv_lens.locate_example_pool must be 'mean' or 'max', got {self.locate_example_pool!r}")


def load_config(
    path: str | Path, dataset_config: str | Path | None = None, overrides: dict | None = None
) -> tuple[Config, QkvLensConfig]:
    # overrides: a pre-coerced nested dict (main.py's --set), merged in last so CLI overrides always win.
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

    if overrides:
        raw = _deep_merge(raw, overrides)

    qkv_lens_section = raw.pop("qkv_lens", {}) or {}
    known = {f for f in QkvLensConfig.__dataclass_fields__}
    unknown = set(qkv_lens_section) - known
    if unknown:
        raise ValueError(f"unknown key(s) in 'qkv_lens': {sorted(unknown)}. Valid: {sorted(known)}")
    qkv_lens_cfg = QkvLensConfig(**dict(qkv_lens_section))
    qkv_lens_cfg.validate()

    cfg = _build(raw)
    return cfg, qkv_lens_cfg


SECTION_CLASSES = {"llm": LLMConfig, "dataset": DatasetConfig, "qkv_lens": QkvLensConfig}
