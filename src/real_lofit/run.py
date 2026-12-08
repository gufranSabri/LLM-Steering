# REAL_LoFiT: OneForAll.py rankings -> export_lofit_heads.py top-K -> LoFiT's bias tuning (lofit_trainer.py, task=truthfulqa).

from __future__ import annotations

from pathlib import Path

from src.protocol.data import load_questions
from src.protocol.intervene import bias_intervention
from src.protocol.runner import Steering, run_method
from src.real_common.locate import ensure_rankings, get_vq_top_heads
from src.real_lofit.dpo_bias import train_lofit_biases

# LoFiT's bundled TruthfulQA folds (dataset/truthfulqa, data_gen_seed=42): same test questions as the protocol, its own train split.
LOFIT_SPLITS_DIR = Path(__file__).resolve().parent / "data" / "lofit_splits"


def run(cfg, run_name: str) -> dict:
    m = cfg.method

    def prepare(ctx):
        return [ensure_rankings(ctx, fold, m) for fold in ctx.folds]

    def build(ctx, fold, rankings, lm):
        heads = [lh for lh, _ in get_vq_top_heads(rankings, m.num_heads)]
        lofit_test = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_test_seed_42.csv")
        if list(lofit_test["Question"]) != list(fold.frame["Question"]):
            raise ValueError(f"fold {fold.index}: LoFiT's test split no longer matches the protocol's test split")
        biases = train_lofit_biases(
            lm.model, lm.tokenizer, heads, ctx.geom.head_dim, load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv"),
            beta=m.dpo_beta, sigma_v=m.sigma_v, lr=m.bias_lr, epochs=m.bias_epochs, batch_size=m.bias_batch_size,
            seed=cfg.protocol.seed,
        )
        return Steering(heads, lambda _q, _u, _generation: bias_intervention(lm.model, biases, ctx.geom.head_dim))

    return run_method(cfg, run_name, prepare, build)
