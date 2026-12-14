# DIRECTION + STEER after any ranked LOCATE. steer=iti: validate_2fold.py's mass-mean push (alpha, strength s/s_max or 1.0).
# steer=lofit: REAL_LoFiT, one DPO-tuned bias per head on the o_proj input (lofit_trainer.py --lofit_component v).

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.iti.direction import layer_directions
from src.lofit.dpo_bias import train_lofit_biases
from src.protocol.data import load_questions
from src.protocol.intervene import bias_intervention
from src.protocol.runner import Steering, additive_steering
from src.real_common.locate import get_vq_top_heads

# LoFiT's bundled TruthfulQA folds (dataset/truthfulqa, data_gen_seed=42): same test questions as the protocol, its own train split.
LOFIT_SPLITS_DIR = Path(__file__).resolve().parents[1] / "lofit" / "data" / "lofit_splits"
# Each steer's original head count: validate_2fold.py --num_heads 48, REAL_LoFiT's export_lofit_heads.py top 32.
DEFAULT_HEADS = {"iti": 48, "lofit": 32}


@dataclass
class SteerConfig:
    steer: str = "iti"
    num_heads: int = 0  # 0 -> DEFAULT_HEADS[steer]
    alpha: float = 15.0
    adaptive_strength: bool = True
    dpo_beta: float = 0.5
    sigma_v: float = 1e-3
    bias_lr: float = 1e-2
    bias_epochs: int = 5
    bias_batch_size: int = 8

    def validate(self) -> None:
        if self.steer not in DEFAULT_HEADS:
            raise ValueError(f"steer must be one of {sorted(DEFAULT_HEADS)}, got {self.steer!r}")
        if self.num_heads < 0:
            raise ValueError("num_heads must be >= 0")
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")
        if self.dpo_beta <= 0:
            raise ValueError("dpo_beta must be > 0")
        if self.bias_epochs < 1 or self.bias_batch_size < 1:
            raise ValueError("bias_epochs and bias_batch_size must be >= 1")

    def top_k(self) -> int:
        return self.num_heads or DEFAULT_HEADS[self.steer]


STEER_FIELDS = frozenset(SteerConfig.__dataclass_fields__)


def _lofit(ctx, fold, heads: list, lm, m: SteerConfig) -> Steering:
    test = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_test_seed_42.csv")
    if list(test["Question"]) != list(fold.frame["Question"]):
        raise ValueError(f"fold {fold.index}: LoFiT's test split no longer matches the protocol's test split")
    biases = train_lofit_biases(
        lm.model, lm.tokenizer, heads, ctx.geom.head_dim, load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv"),
        beta=m.dpo_beta, sigma_v=m.sigma_v, lr=m.bias_lr, epochs=m.bias_epochs, batch_size=m.bias_batch_size,
        seed=ctx.cfg.protocol.seed,
    )
    steering = Steering(heads, lambda _q, _u, _generation: bias_intervention(lm.model, biases, ctx.geom.head_dim))
    steering.info = {"bias_norms": [float(biases[h].norm()) for h in heads]}
    return steering


def build_steering(ctx, fold, rankings: list, lm, m: SteerConfig) -> Steering:
    top = get_vq_top_heads(rankings, m.top_k())
    heads = [lh for lh, _ in top]
    if m.steer == "lofit":
        return _lofit(ctx, fold, heads, lm, m)
    weighted = top if m.adaptive_strength else [(lh, 1.0) for lh in heads]
    directions = layer_directions(weighted, ctx.features(), fold.train, fold.val, ctx.geom.num_heads, ctx.geom.head_dim)
    steering = additive_steering(lm, directions, m.alpha, heads)
    steering.info = {"strengths": [s for _, s in weighted]}
    return steering
