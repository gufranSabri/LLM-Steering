# real_lofit's own method config -- loaded separately from src.config.Config,
# same split every method under src/ follows (see src/iti/utils/config.py).

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import Config, DatasetConfig, DEFAULT_CONFIG, LLMConfig, _build, _deep_merge


@dataclass
class RealLofitConfig:
    # LOCATE budget: REAL paper's own Table 2 reports "32 for REAL_LoFiT" for
    # Llama2-7B-class models (vs. LoFiT's own paper default of 3% ~= 32 heads
    # for Llama2-7B, arXiv:2406.01563 Sec 4) -- matched here, NOT real_iti's
    # 48 (ITI's own K), since REAL_LoFiT and REAL_ITI use different base
    # methods with different native head budgets.
    num_heads: int = 32
    num_fold: int = 2
    val_ratio: float = 0.2
    seed: int = 42
    max_new_tokens: int = 50
    judge_backend: str = "ollama"  # "ollama" | "novita"
    judge_model: str = "qwen3.8:27b"
    eval_mc: bool = False

    # LOCATE: REAL's own VQ-AE + AUC scoring (src/real_common/), identical
    # fields/defaults to real_iti's config -- src/real_common/locate.py reads
    # these duck-typed, so field names must match real_iti's RealItiConfig.
    num_semantic_units: int = 8
    codebook_size: int = 32
    commitment_beta: float = 0.25
    contrastive_weight: float = 1e-3
    contrastive_temperature: float = 0.1
    vqae_epochs: int = 20
    vqae_lr: float = 1e-3
    vqae_batch_size: int = 32
    gru_hidden: int = 64
    gru_epochs: int = 10
    gru_lr: float = 1e-3

    # DIRECTION: LoFiT's own Step 2 (Bias Tuning), via DPO -- Yin et al. 2024
    # Appendix C.1/D: AdamW eps=1e-8 (hardcoded in dpo_bias.py, not configurable
    # here since the paper never varies it), weight_decay=0.01 (ditto), beta=0.5
    # implicit-reward temperature, sigma_v=0.001 bias init std, 5 epochs,
    # batch_size=8. bias_lr defaults to Table 6's 3%-head Llama2-7B TruthfulQA
    # rate (1e-2); override via --set real_lofit.bias_lr=... for other budgets.
    dpo_beta: float = 0.5
    sigma_v: float = 0.001
    bias_lr: float = 1e-2
    bias_epochs: int = 5
    bias_batch_size: int = 8

    def validate(self) -> None:
        if self.num_heads < 1:
            raise ValueError("real_lofit.num_heads must be >= 1")
        if self.num_fold < 2:
            raise ValueError("real_lofit.num_fold must be >= 2")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("real_lofit.val_ratio must be in (0, 1)")
        if self.max_new_tokens < 1:
            raise ValueError("real_lofit.max_new_tokens must be >= 1")
        if self.judge_backend not in ("ollama", "novita"):
            raise ValueError(f"real_lofit.judge_backend must be 'ollama' or 'novita', got {self.judge_backend!r}")
        if self.num_semantic_units < 1:
            raise ValueError("real_lofit.num_semantic_units must be >= 1")
        if self.codebook_size < 1:
            raise ValueError("real_lofit.codebook_size must be >= 1")
        if self.vqae_epochs < 1:
            raise ValueError("real_lofit.vqae_epochs must be >= 1")
        if self.gru_epochs < 1:
            raise ValueError("real_lofit.gru_epochs must be >= 1")
        if self.dpo_beta <= 0:
            raise ValueError("real_lofit.dpo_beta must be > 0")
        if self.bias_epochs < 1:
            raise ValueError("real_lofit.bias_epochs must be >= 1")
        if self.bias_batch_size < 1:
            raise ValueError("real_lofit.bias_batch_size must be >= 1")


def load_config(
    path: str | Path, dataset_config: str | Path | None = None, overrides: dict | None = None
) -> tuple[Config, RealLofitConfig]:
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

    section = raw.pop("real_lofit", {}) or {}
    known = {f for f in RealLofitConfig.__dataclass_fields__}
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"unknown key(s) in 'real_lofit': {sorted(unknown)}. Valid: {sorted(known)}")
    real_lofit_cfg = RealLofitConfig(**dict(section))
    real_lofit_cfg.validate()

    cfg = _build(raw)
    return cfg, real_lofit_cfg


SECTION_CLASSES = {"llm": LLMConfig, "dataset": DatasetConfig, "real_lofit": RealLofitConfig}
