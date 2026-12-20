# QKV-Lens as a teacher for LoFiT: TruthfulQA's answer pairs, each token's log-probability weighted by how much it moved the detector's verdict.

from __future__ import annotations

from src._vendor.logger import get_logger
from src.protocol.runner import run_method
from src.qkv_lens.answers import counts, dataset_answers
from src.qkv_lens.lens import lens_weights
from src.qkv_lens.lofit import lofit_pushes, steering
from src.qkv_lens.notes import write_notes

log = get_logger(__name__)


def run(cfg, run_name: str) -> dict:
    def prepare(ctx):
        answers = dataset_answers(ctx)
        for fold in ctx.folds:
            log.info(f"fold {fold.index}: TruthfulQA's answers to the train questions: {counts(answers, fold.train)}")
        weights, report = lens_weights(ctx, answers) if cfg.method.weights == "lens" else (None, {})
        states, pairs = lofit_pushes(ctx, answers, weights)
        write_notes(ctx, answers, weights, report, pairs)
        return states

    return run_method(cfg, run_name, prepare, lambda ctx, _fold, state, lm: steering(ctx, state, lm))
