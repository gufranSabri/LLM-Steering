# real_iti's own method config -- loaded separately from src.config.Config,
# same split every method under src/ follows (see src/iti/utils/config.py).

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import Config, DatasetConfig, DEFAULT_CONFIG, LLMConfig, _build, _deep_merge


@dataclass
class RealItiConfig:
    # Shared with ITI (same budget/protocol, for direct comparability -- paper
    # reports REAL_ITI vs ITI head-to-head under identical num_heads/alpha/folds).
    num_heads: int = 48
    alpha: float = 15.0
    num_fold: int = 2
    val_ratio: float = 0.2
    seed: int = 42
    max_new_tokens: int = 50
    judge_backend: str = "ollama"  # "ollama" | "novita"
    judge_model: str = "qwen3.8:27b"
    capability_n_examples: int = 200
    eval_mc: bool = False
    eval_capability: bool = False

    # REAL-specific: VQ-AE (paper Eq. 3-5, Appendix A.1). Field names match
    # real_lofit's own config exactly -- src/real_common/locate.py reads these
    # duck-typed off whichever config it's handed.
    num_semantic_units: int = 8   # U
    codebook_size: int = 32       # K
    commitment_beta: float = 0.25  # beta in Eq. 5
    contrastive_weight: float = 1e-3  # alpha in Eq. 7 (L_VQ + alpha * L_SC)
    contrastive_temperature: float = 0.1  # tau in Eq. 6 -- NOT specified numerically in the paper; SupCon's own default
    vqae_epochs: int = 20
    vqae_lr: float = 1e-3
    vqae_batch_size: int = 32

    # REAL-specific: autoregressive scoring prior (Eq. 8-10, Appendix A.1).
    gru_hidden: int = 64
    gru_epochs: int = 10
    gru_lr: float = 1e-3

    # Steering strength: Eq. 2 (fixed, same as ITI) vs Eq. 11 (adaptive, scaled by s/s_max).
    adaptive_strength: bool = True

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("real_iti.num_heads must be >= 1")
        if self.alpha <= 0:
            raise ValueError("real_iti.alpha must be > 0")
        if self.num_fold < 2:
            raise ValueError("real_iti.num_fold must be >= 2")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("real_iti.val_ratio must be in (0, 1)")
        if self.max_new_tokens < 1:
            raise ValueError("real_iti.max_new_tokens must be >= 1")
        if self.capability_n_examples < 1:
            raise ValueError("real_iti.capability_n_examples must be >= 1")
        if self.judge_backend not in ("ollama", "novita"):
            raise ValueError(f"real_iti.judge_backend must be 'ollama' or 'novita', got {self.judge_backend!r}")
        if self.num_semantic_units < 1:
            raise ValueError("real_iti.num_semantic_units must be >= 1")
        if self.codebook_size < 1:
            raise ValueError("real_iti.codebook_size must be >= 1")
        if self.vqae_epochs < 1:
            raise ValueError("real_iti.vqae_epochs must be >= 1")
        if self.gru_epochs < 1:
            raise ValueError("real_iti.gru_epochs must be >= 1")


def load_config(
    path: str | Path, dataset_config: str | Path | None = None, overrides: dict | None = None
) -> tuple[Config, RealItiConfig]:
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

    section = raw.pop("real_iti", {}) or {}
    known = {f for f in RealItiConfig.__dataclass_fields__}
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"unknown key(s) in 'real_iti': {sorted(unknown)}. Valid: {sorted(known)}")
    real_iti_cfg = RealItiConfig(**dict(section))
    real_iti_cfg.validate()

    cfg = _build(raw)
    return cfg, real_iti_cfg


SECTION_CLASSES = {"llm": LLMConfig, "dataset": DatasetConfig, "real_iti": RealItiConfig}
