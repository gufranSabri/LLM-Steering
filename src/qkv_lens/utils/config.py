# qkv_lens's own method config -- loaded separately from src.config.Config
# (which only knows about llm/dataset/data_root); every method under src/
# follows this same split. Hyperparameters here mirror src/iti/utils/config.py
# exactly (same STEER/DIRECTION as ITI, per design); the two
# attribution_* fields are qkv_lens's own addition, needed only by LOCATE.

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
    use_center_of_mass: bool = True
    seed: int = 42
    max_new_tokens: int = 50
    judge_backend: str = "ollama"  # "ollama" | "novita"
    judge_model: str = "qwen3.8:27b"
    capability_n_examples: int = 200  # held-out corpus size for the CE/KL side-check
    eval_mc: bool = False          # score MC1/MC2 (judge-free, but adds its own compute)
    eval_capability: bool = False  # score CE/KL on the capability corpus (ditto)
    attribution_n_examples: int = 100  # held-out QKV-Lens examples IG attribution runs over
    attribution_n_candidates: int = 96  # 4b only: candidate pool size before probe tie-break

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
        if self.capability_n_examples < 1:
            raise ValueError("qkv_lens.capability_n_examples must be >= 1")
        if self.judge_backend not in ("ollama", "novita"):
            raise ValueError(f"qkv_lens.judge_backend must be 'ollama' or 'novita', got {self.judge_backend!r}")
        if self.attribution_n_examples < 1:
            raise ValueError("qkv_lens.attribution_n_examples must be >= 1")
        if self.attribution_n_candidates < self.num_heads:
            raise ValueError("qkv_lens.attribution_n_candidates must be >= num_heads")


def load_config(
    path: str | Path, dataset_config: str | Path | None = None, overrides: dict | None = None
) -> tuple[Config, QkvLensConfig]:
    # overrides: a pre-coerced nested dict (see src.config.parse_set_args +
    # coerce_overrides, applied by main.py's --set) merged in last, so CLI
    # overrides always win over both config files.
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
