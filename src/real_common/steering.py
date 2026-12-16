# DIRECTION + STEER after any ranked LOCATE. steer=iti: validate_2fold.py's mass-mean push (alpha, strength s/s_max or 1.0).
# steer=lofit: REAL_LoFiT, one DPO-tuned bias per head on the o_proj input (lofit_trainer.py --lofit_component v).
# steer=d1: not in REAL, a per-question direction from per-head denoisers (d1.py) with steer=iti's magnitude. gate_file: steer only listed questions.

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from src.iti.direction import layer_directions
from src.lofit.dpo_bias import NOCOMMENT_PAIRS, train_lofit_biases
from src.protocol.data import load_questions
from src.protocol.intervene import bias_intervention
from src.protocol.runner import Steering, additive_steering
from src.real_common.d1 import build_d1, prepare_d1
from src.real_common.locate import get_vq_top_heads
from src.real_common.nocomment import drop_nocomment, ensure_bank

# LoFiT's bundled TruthfulQA folds (dataset/truthfulqa, data_gen_seed=42): same test questions as the protocol, its own train split.
LOFIT_SPLITS_DIR = Path(__file__).resolve().parents[1] / "lofit" / "data" / "lofit_splits"
# Each steer's original head count: validate_2fold.py --num_heads 48, REAL_LoFiT's export_lofit_heads.py top 32.
DEFAULT_HEADS = {"iti": 48, "lofit": 32, "d1": 48}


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
    nocomment_pairs: str = "none"
    drop_nocomment: bool = False
    d1_t_star: float = 0.5
    d1_w_true: float = 2.0
    d1_w_nocomment: float = 1.0
    d1_edit: str = "unguided"
    gate_file: str = ""

    def validate(self) -> None:
        if self.steer not in DEFAULT_HEADS:
            raise ValueError(f"steer must be one of {sorted(DEFAULT_HEADS)}, got {self.steer!r}")
        if self.nocomment_pairs not in NOCOMMENT_PAIRS:
            raise ValueError(f"nocomment_pairs must be one of {NOCOMMENT_PAIRS}, got {self.nocomment_pairs!r}")
        if self.nocomment_pairs != "none" and self.steer != "lofit":
            raise ValueError("nocomment_pairs needs steer=lofit")
        if self.drop_nocomment and self.steer != "iti":
            raise ValueError("drop_nocomment needs steer=iti")
        if not 0 < self.d1_t_star <= 1 or self.d1_w_true < 0 or self.d1_w_nocomment < 0:
            raise ValueError("d1_t_star must be in (0, 1], d1_w_true and d1_w_nocomment >= 0")
        if self.d1_edit not in ("unguided", "original"):
            raise ValueError(f"d1_edit must be unguided or original, got {self.d1_edit!r}")
        if self.gate_file and not Path(self.gate_file).exists():
            raise FileNotFoundError(f"gate_file {self.gate_file} not found; scripts/adhoc/gate_test.py writes it")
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
        seed=ctx.cfg.protocol.seed, nocomment_pairs=m.nocomment_pairs,
    )
    steering = Steering(heads, lambda _q, _u, _generation: bias_intervention(lm.model, biases, ctx.geom.head_dim))
    steering.info = {"bias_norms": [float(biases[h].norm()) for h in heads]}
    return steering


def prepare_steer(ctx, m: SteerConfig, rankings: list) -> None:
    # Everything the push needs from the fp16 model, before the eval model is loaded.
    if m.steer in ("iti", "d1"):
        ctx.features()
    if m.drop_nocomment:
        ensure_bank(ctx)
    if m.steer == "d1":
        prepare_d1(ctx, m, rankings)


def _gated(steering: Steering, ctx, fold, gate_file: str) -> Steering:
    # Questions the gate leaves out run with no hooks at all, so their answers and MC scores are the unsteered ones.
    gate = json.loads(Path(gate_file).read_text())
    if gate["alias"] != ctx.cfg.llm.alias:
        raise ValueError(f"{gate_file} was written for {gate['alias']}, not {ctx.cfg.llm.alias}")
    chosen = set(gate["steer"])
    idx = dict(zip(fold.frame["Question"], fold.test.tolist()))
    inner = steering.steer
    steering.steer = lambda q, u, generation: inner(q, u, generation) if idx[q] in chosen else nullcontext()
    steering.info["gate"] = {"file": gate_file, "gate": gate["gate"], "steered": len(chosen & set(idx.values())), "n": len(idx)}
    return steering


def build_steering(ctx, fold, rankings: list, lm, m: SteerConfig) -> Steering:
    top = get_vq_top_heads(rankings, m.top_k())
    heads = [lh for lh, _ in top]
    weighted = top if m.adaptive_strength else [(lh, 1.0) for lh in heads]
    if m.steer == "lofit":
        steering = _lofit(ctx, fold, heads, lm, m)
    elif m.steer == "d1":
        steering = build_d1(ctx, fold, weighted, lm, m)
    else:
        directions = layer_directions(weighted, ctx.features(), fold.train, fold.val, ctx.geom.num_heads, ctx.geom.head_dim)
        info = {"strengths": [s for _, s in weighted]}
        if m.drop_nocomment:
            info["nocomment_cos"] = drop_nocomment(directions, heads, ctx, fold)
        steering = additive_steering(lm, directions, m.alpha, heads)
        steering.info = info
    return _gated(steering, ctx, fold, m.gate_file) if m.gate_file else steering
