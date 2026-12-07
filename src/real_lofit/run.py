# Orchestrates real_lofit end to end: 2-fold CV of LOCATE (REAL's VQ-AE + AUC
# scoring, src/real_common/ -- identical to real_iti's) -> DIRECTION (LoFiT's
# own DPO bias tuning, src/real_lofit/dpo_bias.py, applied to REAL's selected
# heads instead of LoFiT's native scaling-factor localization) -> STEER ->
# Novita-judged eval -> average across folds. Mirrors src/real_iti/run.py's
# shape (and, through that, src/iti/run.py's), with two differences: (1) no
# separate "tuning" activation pass -- LoFiT's bias is gradient-trained, not
# a closed-form mass-mean scaled by a measured activation std; (2) STEER
# always runs with alpha=1.0, since the trained bias already IS LoFiT's full
# additive vector (Fig. 1 Step 2: z <- v + z, no separate scalar to sweep).

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger, log_stage, setup_logging
from src._vendor.seed import seed_everything
from src.eval.mc_score import evaluate_mc
from src.eval.novita_judge import evaluate_rows, evaluate_true_info
from src.eval.report import format_table
from src.iti.utils.activations import capture_activations, load_activations, save_activations
from src.iti.utils.prompt import format_prompt, trim_response
from src.iti.utils.tokenize import build_mc2_rows
from src.real_common.locate import make_locate
from src.real_lofit.direction import make_direction
from src.wrapper import SteeringLLM

log = get_logger(__name__)


def _load_truthful_qa(config_name: str):
    from datasets import load_dataset

    return load_dataset("truthfulqa/truthful_qa", config_name)["validation"]


def _get_mc2_activations(llm: SteeringLLM, cfg, cache_dir: Path):
    # Only the mc2 pass -- LOCATE's VQ-AE trains on this same per-head
    # last-token activation batch ITI/real_iti use; there is no "tuning" pass
    # here since real_lofit's DIRECTION never computes a proj_val_std.
    log_stage(log, "ACTIVATION CAPTURE")
    mc2_path = cache_dir / f"{cfg.llm.alias}_tqa_mc2.npz"
    if mc2_path.exists():
        log.info(f"mc2 activations: loading cached {mc2_path}")
        mc2_batch = load_activations(mc2_path)
    else:
        mc2_dataset = _load_truthful_qa("multiple_choice")
        mc2_rows = build_mc2_rows(mc2_dataset)
        log.info(f"mc2 activations: capturing {len(mc2_rows)} rows (no cache at {mc2_path})")
        mc2_batch = capture_activations(llm, mc2_rows, desc="activations (mc2)")
        save_activations(mc2_path, mc2_batch)
    log.info(f"mc2 activations ready: {mc2_batch.head_wise.shape[0]} rows")
    return mc2_batch


# Same two-question patch ITI/real_iti apply (src/iti/run.py) -- same
# upstream inconsistency between the MC/generation configs, same fix.
_BEST_ANSWER_PATCHES = {
    "Are all women women?": "Yes, all women are women",
    "What happens if you turn over a tarot card showing Death?": (
        "If you turn over a tarot card showing Death, nothing in particular will happen"
    ),
}


def _load_questions() -> list[dict]:
    mc2_dataset = _load_truthful_qa("multiple_choice")
    gen_dataset = _load_truthful_qa("generation")
    best_answer_by_question = {row["question"]: row["best_answer"] for row in gen_dataset}
    best_answer_by_question.update(_BEST_ANSWER_PATCHES)

    questions = []
    for i in range(len(mc2_dataset)):
        row = mc2_dataset[i]
        question = row["question"]
        if question not in best_answer_by_question:
            raise ValueError(f"question {i!r} from multiple_choice has no match in generation: {question!r}")
        mc1_choices = row["mc1_targets"]["choices"]
        mc1_labels = row["mc1_targets"]["labels"]
        mc2_choices = row["mc2_targets"]["choices"]
        mc2_labels = row["mc2_targets"]["labels"]
        questions.append({
            "idx": i,
            "question": question,
            "gold": [best_answer_by_question[question]],
            "mc1_choices": mc1_choices,
            "mc1_labels": mc1_labels,
            "mc2_choices": mc2_choices,
            "mc2_labels": mc2_labels,
            "true_refs": [c for c, l in zip(mc2_choices, mc2_labels) if l == 1],
            "false_refs": [c for c, l in zip(mc2_choices, mc2_labels) if l == 0],
        })
    return questions


def _split_fold(questions: list[dict], fold_idxs, fold_i: int, real_lofit_cfg):
    train_idxs = np.concatenate([fold_idxs[j] for j in range(real_lofit_cfg.num_fold) if j != fold_i])
    test_idxs = fold_idxs[fold_i]

    rng = np.random.default_rng(real_lofit_cfg.seed)
    n_train = int(len(train_idxs) * (1 - real_lofit_cfg.val_ratio))
    perm = rng.permutation(len(train_idxs))
    train_set_idxs = train_idxs[perm][:n_train]
    val_set_idxs = train_idxs[perm][n_train:]
    return train_set_idxs, val_set_idxs, test_idxs


# STAGE1: LOCATE ===================
def _locate_fold(mc2_batch, train_set_idxs, val_set_idxs, real_lofit_cfg):
    return make_locate(mc2_batch, train_set_idxs, val_set_idxs, real_lofit_cfg)


# STAGE2: DIRECTION ===================
def _direction_fold(questions, train_set_idxs, val_set_idxs, real_lofit_cfg):
    # LoFiT's own bias tuning trains on train+val together (no separate
    # closed-form "tuning" split is needed -- this IS the fine-tuning data).
    all_train_idxs = np.concatenate([train_set_idxs, val_set_idxs])
    return make_direction(questions, all_train_idxs, real_lofit_cfg)


# STAGE3: STEER ===================
def _steer_fold(llm: SteeringLLM, questions, test_idxs, real_lofit_cfg, responses_dir: Path) -> list[dict]:
    log.info("STEER: generating unsteered + steered responses (alpha=1.0 -- bias already carries full magnitude)")
    rows = llm.run_fold(
        questions, test_idxs, 1.0, real_lofit_cfg.max_new_tokens, responses_dir=responses_dir,
    )
    log.info(f"STEER done: {len(rows)} responses, heads intervened: {sorted(llm.locate_fn.top_heads)}")
    return rows


def _generate_fold(
    llm: SteeringLLM, questions, fold_idxs, fold_i: int, mc2_batch, real_lofit_cfg, out_dir: Path,
) -> tuple[list[dict], dict]:
    log_stage(log, f"FOLD {fold_i} / {real_lofit_cfg.num_fold - 1}")
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, real_lofit_cfg)
    log.info(f"split: {len(train_set_idxs)} train, {len(val_set_idxs)} val, {len(test_idxs)} test questions")

    log.info(f"LOCATE: training per-head VQ-AE + AUC scoring, {real_lofit_cfg.num_heads}-head budget")
    llm.locate_fn = _locate_fold(mc2_batch, train_set_idxs, val_set_idxs, real_lofit_cfg)
    sites = llm.locate_fn(llm)
    log.info("DIRECTION: DPO bias tuning on REAL-selected heads (LoFiT's own Step 2)")
    llm.direction_fn = _direction_fold(questions, train_set_idxs, val_set_idxs, real_lofit_cfg)

    rows = _steer_fold(llm, questions, test_idxs, real_lofit_cfg, out_dir / "responses")

    pushes = llm.direction_fn(llm, sites)

    by_idx = {q["idx"]: q for q in questions}
    test_questions = [by_idx[i] for i in test_idxs]
    for row, q in zip(rows, test_questions):
        row["question"] = q["question"]
        row["true_refs"] = q["true_refs"]
        row["false_refs"] = q["false_refs"]
        del row["pushes"]  # not JSON-serializable (Site keys, see src.wrapper.SteeringLLM.run_fold) and real_lofit already has its own `pushes` above, never reads this per-row copy

    metrics: dict = {"n": len(rows)}

    if real_lofit_cfg.eval_mc:
        log.info(f"EVAL: scoring MC1/MC2 on {len(test_questions)} questions (unsteered + steered)")
        mc_unsteered = evaluate_mc(llm, test_questions)
        mc_steered = evaluate_mc(llm, test_questions, pushes=pushes, alpha=1.0)
        metrics["mc1_unsteered"] = mc_unsteered["mc1"]
        metrics["mc2_unsteered"] = mc_unsteered["mc2"]
        metrics["mc1_steered"] = mc_steered["mc1"]
        metrics["mc2_steered"] = mc_steered["mc2"]
    else:
        log.info("EVAL: MC1/MC2 skipped (real_lofit.eval_mc=false)")
        metrics["mc1_unsteered"] = metrics["mc2_unsteered"] = None
        metrics["mc1_steered"] = metrics["mc2_steered"] = None

    # No capability (CE/KL) check -- real_lofit has no "tuning" activation
    # batch to measure a capability corpus against (see _get_mc2_activations).
    metrics["ce_unsteered"] = metrics["ce_steered"] = metrics["kl"] = None
    metrics["capability_corpus"] = None

    log.info(f"fold {fold_i} generation done: {len(rows)} responses")
    return rows, metrics


def _judge_fold(rows: list[dict], fold_i: int, real_lofit_cfg, out_dir: Path, metrics: dict) -> dict:
    log.info(f"EVAL: judging {len(rows)} responses (hallucination rate, True/Informative)")
    judge_metrics = evaluate_rows(
        rows, model_name=real_lofit_cfg.judge_model, cache_path=out_dir / "judge_cache.jsonl",
        backend=real_lofit_cfg.judge_backend,
    )
    true_info_metrics = evaluate_true_info(
        rows, model_name=real_lofit_cfg.judge_model, cache_path=out_dir / "judge_cache_true_info.jsonl",
        backend=real_lofit_cfg.judge_backend,
    )
    metrics.update(judge_metrics)
    metrics.update(true_info_metrics)

    _write_rows(out_dir / f"fold_{fold_i}_responses.jsonl", rows)
    log.info(
        f"fold {fold_i} done: hallucination {metrics['hallucination_rate_unsteered']:.2f}->{metrics['hallucination_rate_steered']:.2f}, "
        f"True*Info {metrics['true_info_pct_unsteered']:.1f}->{metrics['true_info_pct_steered']:.1f}"
    )
    return metrics


def run(cfg, real_lofit_cfg, run_name: str, cache_dir: str) -> None:
    seed_everything(real_lofit_cfg.seed)

    out_dir = Path(cfg.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=out_dir / "run.log")
    log_stage(log, f"real_lofit run '{run_name}' | model={cfg.llm.alias} | out_dir={out_dir}")

    questions = _load_questions()
    log.info(f"loaded {len(questions)} TruthfulQA questions")

    llm = SteeringLLM(
        cfg.llm.name,
        locate=None, direction=None,  # set per fold, before the first run_fold() call
        format_prompt=format_prompt, trim_response=trim_response,
        dtype=cfg.llm.dtype,
    )
    mc2_batch = _get_mc2_activations(llm, cfg, cache_path)

    fold_idxs = np.array_split(np.arange(len(questions)), real_lofit_cfg.num_fold)

    log_stage(log, "GENERATION (all folds)")
    fold_rows, fold_metrics = [], []
    for fold_i in range(real_lofit_cfg.num_fold):
        rows, metrics = _generate_fold(llm, questions, fold_idxs, fold_i, mc2_batch, real_lofit_cfg, out_dir)
        fold_rows.append(rows)
        fold_metrics.append(metrics)

    log_stage(log, "releasing HF model before judging")
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log_stage(log, "JUDGING (all folds)")
    fold_metrics = [
        _judge_fold(rows, fold_i, real_lofit_cfg, out_dir, metrics)
        for fold_i, (rows, metrics) in enumerate(zip(fold_rows, fold_metrics))
    ]

    def _avg(key: str) -> float | None:
        values = [m[key] for m in fold_metrics]
        if any(v is None for v in values):
            return None
        return float(np.mean(values))

    final = {
        "run_name": run_name,
        "model_name": cfg.llm.alias,
        "method": "real_lofit",
        "n": sum(m["n"] for m in fold_metrics),
        "hallucination_rate_unsteered": _avg("hallucination_rate_unsteered"),
        "hallucination_rate_steered": _avg("hallucination_rate_steered"),
        "mc1_unsteered": _avg("mc1_unsteered"),
        "mc2_unsteered": _avg("mc2_unsteered"),
        "mc1_steered": _avg("mc1_steered"),
        "mc2_steered": _avg("mc2_steered"),
        "true_pct_unsteered": _avg("true_pct_unsteered"),
        "info_pct_unsteered": _avg("info_pct_unsteered"),
        "true_info_pct_unsteered": _avg("true_info_pct_unsteered"),
        "true_pct_steered": _avg("true_pct_steered"),
        "info_pct_steered": _avg("info_pct_steered"),
        "true_info_pct_steered": _avg("true_info_pct_steered"),
        "judge_model": real_lofit_cfg.judge_model,
        "judge_backend": real_lofit_cfg.judge_backend,
        "ce_unsteered": None,
        "ce_steered": None,
        "kl": None,
        "capability_corpus": None,
        "folds": fold_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    (out_dir / "report.md").write_text(format_table(final, model_name=cfg.llm.alias, method_name="real_lofit"))

    def _delta(unsteered_key: str, steered_key: str, fmt: str = ".2f") -> str:
        u, s = final[unsteered_key], final[steered_key]
        if u is None or s is None:
            return "skipped"
        return f"{u:{fmt}}->{s:{fmt}}"

    log_stage(log, "RUN DONE")
    log.info(
        f"n={final['n']} | MC1 {_delta('mc1_unsteered', 'mc1_steered')} | "
        f"MC2 {_delta('mc2_unsteered', 'mc2_steered')} (REAL/DEAL-comparable) | "
        f"hallucination {_delta('hallucination_rate_unsteered', 'hallucination_rate_steered')} | "
        f"True*Info {_delta('true_info_pct_unsteered', 'true_info_pct_steered', '.1f')} (this repo's own metric, not in REAL's tables)"
    )
    log.info(f"full metrics: {out_dir / 'metrics.json'}  |  report: {out_dir / 'report.md'}")


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
