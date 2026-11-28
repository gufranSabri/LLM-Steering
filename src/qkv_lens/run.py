# Orchestrates QKV-Lens end to end: same data pipeline as ITI (get
# activations for DIRECTION, 2-fold CV, Novita-judged eval, average across
# folds) -- reused directly from src.iti.run, not duplicated, since only
# LOCATE differs between the two methods. STAGE1/LOCATE below is the one
# genuinely new piece: per-instance saliency-based head picking via the
# trained QKV hallucination detector (src/qkv_lens/utils/detector.py).

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src._vendor.logger import get_logger, setup_logging
from src._vendor.seed import seed_everything
from src.eval.novita_judge import evaluate_rows
from src.iti.run import _get_activations, _load_questions, _split_fold, _write_rows
from src.iti.utils.prompt import format_prompt, trim_response
from src.qkv_lens.direction import make_direction
from src.qkv_lens.locate import make_locate
from src.qkv_lens.utils.detector import load_detector
from src.wrapper import SteeringLLM

log = get_logger(__name__)


# STAGE1: LOCATE ===================
def _locate_fold(detector, questions, test_idxs, qkv_lens_cfg):
    return make_locate(
        detector, questions, test_idxs, format_prompt,
        top_k=qkv_lens_cfg.num_heads,
        collapse=qkv_lens_cfg.collapse,
        site_mode=qkv_lens_cfg.site_mode,
        max_new_tokens=qkv_lens_cfg.max_new_tokens,
    )


# STAGE2: DIRECTION ===================
def _direction_fold(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs):
    return make_direction(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs)


# STAGE3: STEER ===================
def _steer_fold(llm: SteeringLLM, questions, test_idxs, qkv_lens_cfg, responses_dir: Path) -> list[dict]:
    return llm.run_fold(questions, test_idxs, qkv_lens_cfg.alpha, qkv_lens_cfg.max_new_tokens, responses_dir=responses_dir)


def _run_fold(llm: SteeringLLM, questions, fold_idxs, fold_i: int, mc2_batch, tuning_batch, detector, qkv_lens_cfg, out_dir: Path) -> dict:
    log.info(f"=== fold {fold_i} ===")
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, qkv_lens_cfg)

    llm.locate_fn = _locate_fold(detector, questions, test_idxs, qkv_lens_cfg)
    llm.direction_fn = _direction_fold(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs)

    rows = _steer_fold(llm, questions, test_idxs, qkv_lens_cfg, out_dir / "responses")

    metrics = evaluate_rows(rows, model_name=qkv_lens_cfg.judge_model, cache_path=out_dir / "judge_cache.jsonl")
    _write_rows(out_dir / f"fold_{fold_i}_responses.jsonl", rows)
    log.info(f"fold {fold_i}: {metrics}")
    return metrics


def run(cfg, qkv_lens_cfg, run_name: str, cache_dir: str) -> None:
    seed_everything(qkv_lens_cfg.seed)

    out_dir = Path(cfg.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=out_dir / "run.log")
    log.info(f"run_name={run_name} method=qkv_lens out_dir={out_dir}")

    if not qkv_lens_cfg.use_center_of_mass:
        raise NotImplementedError("only use_center_of_mass=true (mass-mean direction) is implemented")

    detector = load_detector(qkv_lens_cfg.detector_checkpoint)
    questions = _load_questions()

    # locate/direction are rebound per fold (QKV-Lens's locate is further
    # rebound per TEST QUESTION within a fold -- see src/qkv_lens/locate.py).
    llm = SteeringLLM(
        cfg.llm.name,
        locate=None, direction=None,
        format_prompt=format_prompt, trim_response=trim_response,
        dtype=cfg.llm.dtype,
    )
    mc2_batch, tuning_batch = _get_activations(llm, cfg, qkv_lens_cfg, cache_path)

    fold_idxs = np.array_split(np.arange(len(questions)), qkv_lens_cfg.num_fold)
    fold_metrics = [
        _run_fold(llm, questions, fold_idxs, fold_i, mc2_batch, tuning_batch, detector, qkv_lens_cfg, out_dir)
        for fold_i in range(qkv_lens_cfg.num_fold)
    ]

    final = {
        "n": sum(m["n"] for m in fold_metrics),
        "hallucination_rate_unsteered": float(np.mean([m["hallucination_rate_unsteered"] for m in fold_metrics])),
        "hallucination_rate_steered": float(np.mean([m["hallucination_rate_steered"] for m in fold_metrics])),
        "folds": fold_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    log.info(json.dumps(final, indent=2))
