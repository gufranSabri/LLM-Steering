# Orchestrates qkv_lens end to end: LOCATE (QKV-Lens IG attribution) -> per-instance DIRECTION (proposal 3e) -> STEER -> Novita-judged eval, 2-fold CV. Superseded direction_mode/steer_site variants moved to /legacy.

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
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction_per_instance import make_direction_per_instance
from src.qkv_lens.fold_splits import load_or_compute_folds
from src.qkv_lens.locate import make_locate
from src.qkv_lens.utils.prompt import format_prompt, trim_response
from src.wrapper import SteeringLLM

log = get_logger(__name__)


def _load_truthful_qa(config_name: str):
    from datasets import load_dataset

    return load_dataset("truthfulqa/truthful_qa", config_name)["validation"]


# honest_llama/validation/validate_2fold.py hand-patches these two rows when
# loading its answer CSV, noting "inconsistency between the csv version from
# github and the one from the huggingface dataset" -- same two questions are
# missing/inconsistent in the generation config here, so we patch them the
# same way, keyed by question text since our row order differs from theirs.
_BEST_ANSWER_PATCHES = {
    "Are all women women?": "Yes, all women are women",
    "What happens if you turn over a tarot card showing Death?": (
        "If you turn over a tarot card showing Death, nothing in particular will happen"
    ),
}


def _load_questions() -> list[dict]:
    # mc1_targets and mc2_targets are different target sets by TruthfulQA's own design -- each metric must be scored against its own field.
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


def _split_fold(questions: list[dict], fold_idxs, fold_i: int, qkv_lens_cfg):
    train_idxs = np.concatenate([fold_idxs[j] for j in range(qkv_lens_cfg.num_fold) if j != fold_i])
    test_idxs = fold_idxs[fold_i]

    # REAL_ICLR's validate_2fold.py re-instantiates this RNG with the same plain seed on every fold iteration, not seed + fold_i -- matched here to reproduce theirs.
    rng = np.random.default_rng(qkv_lens_cfg.seed)
    n_train = int(len(train_idxs) * (1 - qkv_lens_cfg.val_ratio))
    perm = rng.permutation(len(train_idxs))
    train_set_idxs = train_idxs[perm][:n_train]
    val_set_idxs = train_idxs[perm][n_train:]
    return train_set_idxs, val_set_idxs, test_idxs


def _direction_fold(llm, cfg, qkv_lens_cfg, fold_i: int, train_set_idxs, val_set_idxs, questions):
    detector_fold_i = 1 - fold_i
    detector = load_detector(cfg.llm.alias, cfg.dataset.name, fold_i=detector_fold_i)
    question_idxs = [int(i) for i in np.concatenate([train_set_idxs, val_set_idxs])]
    return make_direction_per_instance(
        cfg, qkv_lens_cfg, detector, question_idxs, questions, llm, {"o_proj": qkv_lens_cfg.alpha},
        direction_n_clusters=qkv_lens_cfg.direction_n_clusters, locate_n_clusters=qkv_lens_cfg.locate_n_clusters,
        num_heads=qkv_lens_cfg.num_heads,
    )


def _steer_fold(llm: SteeringLLM, questions, test_idxs, qkv_lens_cfg, responses_dir: Path) -> list[dict]:
    log.info(f"STEER: generating {len(test_idxs)} unsteered + steered responses (alpha={qkv_lens_cfg.alpha}, batch_size={qkv_lens_cfg.batch_size})")
    rows = llm.run_fold(
        questions, test_idxs, 1.0, qkv_lens_cfg.max_new_tokens,
        responses_dir=responses_dir, batch_size=qkv_lens_cfg.batch_size,
    )
    log.info(f"STEER done: {len(rows)} responses, heads intervened: {sorted(llm.locate_fn.top_heads)}")
    return rows


def _generate_fold(
    llm: SteeringLLM, questions, fold_idxs, fold_i: int, cfg, qkv_lens_cfg, out_dir: Path, cache_dir: Path,
) -> tuple[list[dict], dict]:
    # Everything that needs the HF model. Ollama judging happens separately in _judge_fold, after the HF model is released (see run()).
    log_stage(log, f"FOLD {fold_i} / {qkv_lens_cfg.num_fold - 1}")
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, qkv_lens_cfg)
    log.info(f"split: {len(train_set_idxs)} train, {len(val_set_idxs)} val, {len(test_idxs)} test questions")

    log.info(f"LOCATE: ranking heads via QKV-Lens attribution, {qkv_lens_cfg.num_heads}-head budget")
    llm.locate_fn = make_locate(cfg, qkv_lens_cfg, fold_i, test_idxs, len(questions), cache_dir)
    log.info("DIRECTION: computing per-instance push vectors (proposal 3e)")
    llm.direction_fn_per_instance = True
    llm.direction_fn = _direction_fold(llm, cfg, qkv_lens_cfg, fold_i, train_set_idxs, val_set_idxs, questions)

    rows = _steer_fold(llm, questions, test_idxs, qkv_lens_cfg, out_dir / "responses")

    by_idx = {q["idx"]: q for q in questions}
    test_questions = [by_idx[i] for i in test_idxs]
    for row, q in zip(rows, test_questions):
        row["question"] = q["question"]
        row["true_refs"] = q["true_refs"]
        row["false_refs"] = q["false_refs"]

    # MC1/MC2: each question scored with its own push (rows[i]["pushes"], the same one STEER used for it). CE/KL stays undefined -- its capability corpus was never routed to a cluster.
    gc.collect()
    torch.cuda.empty_cache()  # STEER's generate() leaves cache allocator fragments that can starve the lm_head's large contiguous allocation
    log.info(f"EVAL: scoring MC1/MC2 on {len(test_questions)} questions (unsteered + own per-question push)")
    mc_unsteered = evaluate_mc(llm, test_questions)
    mc_steered = evaluate_mc(llm, test_questions, pushes=[row["pushes"] for row in rows], alpha=1.0)
    for row in rows:
        del row["pushes"]  # not JSON-serializable (Site keys) and not needed past MC1/MC2 scoring above
    metrics: dict = {
        "n": len(rows),
        "mc1_unsteered": mc_unsteered["mc1"], "mc2_unsteered": mc_unsteered["mc2"],
        "mc1_steered": mc_steered["mc1"], "mc2_steered": mc_steered["mc2"],
        "ce_unsteered": None, "ce_steered": None, "kl": None, "capability_corpus": None,
    }

    log.info(f"fold {fold_i} generation done: {len(rows)} responses")
    return rows, metrics


def _judge_fold(rows: list[dict], fold_i: int, qkv_lens_cfg, out_dir: Path, metrics: dict) -> dict:
    log.info(f"EVAL: judging {len(rows)} responses (hallucination rate, True/Informative)")
    judge_metrics = evaluate_rows(
        rows, model_name=qkv_lens_cfg.judge_model, cache_path=out_dir / "judge_cache.jsonl", backend=qkv_lens_cfg.judge_backend
    )
    true_info_metrics = evaluate_true_info(
        rows, model_name=qkv_lens_cfg.judge_model, cache_path=out_dir / "judge_cache_true_info.jsonl", backend=qkv_lens_cfg.judge_backend
    )
    metrics.update(judge_metrics)
    metrics.update(true_info_metrics)

    _write_rows(out_dir / f"fold_{fold_i}_responses.jsonl", rows)
    log.info(
        f"fold {fold_i} done: hallucination {metrics['hallucination_rate_unsteered']:.2f}->{metrics['hallucination_rate_steered']:.2f}, "
        f"True*Info {metrics['true_info_pct_unsteered']:.1f}->{metrics['true_info_pct_steered']:.1f}"
    )
    return metrics


def run(cfg, qkv_lens_cfg, run_name: str, cache_dir: str) -> None:
    seed_everything(qkv_lens_cfg.seed)

    out_dir = Path(cfg.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=out_dir / "run.log")
    log_stage(log, f"qkv_lens run '{run_name}' | model={cfg.llm.alias} | out_dir={out_dir}")

    questions = _load_questions()
    log.info(f"loaded {len(questions)} TruthfulQA questions")

    llm = SteeringLLM(
        cfg.llm.name,
        locate=None, direction=None,  # set per fold, before the first run_fold() call
        format_prompt=format_prompt, trim_response=trim_response,
        dtype=cfg.llm.dtype,
    )

    # Read from the canonical split file (shared with QKV-Lens/detector.py train --fold-split) so the detector trained for each fold matches STEER's partition exactly.
    fold_idxs = [
        np.array(fold) for fold in
        load_or_compute_folds(cfg.dataset.name, len(questions), qkv_lens_cfg.num_fold)
    ]

    # Pass 1: generation for every fold, HF model resident. Pass 2: Ollama/Novita judging, HF model released -- never co-resident on the GPU.
    log_stage(log, "GENERATION (all folds)")
    fold_rows, fold_metrics = [], []
    for fold_i in range(qkv_lens_cfg.num_fold):
        rows, metrics = _generate_fold(llm, questions, fold_idxs, fold_i, cfg, qkv_lens_cfg, out_dir, cache_path)
        fold_rows.append(rows)
        fold_metrics.append(metrics)

    log_stage(log, "releasing HF model before judging")
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log_stage(log, "JUDGING (all folds)")
    fold_metrics = [
        _judge_fold(rows, fold_i, qkv_lens_cfg, out_dir, metrics)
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
        "method": "qkv_lens",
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
        "judge_model": qkv_lens_cfg.judge_model,
        "judge_backend": qkv_lens_cfg.judge_backend,
        "ce_unsteered": _avg("ce_unsteered"),
        "ce_steered": _avg("ce_steered"),
        "kl": _avg("kl"),
        "capability_corpus": None,
        "folds": fold_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    (out_dir / "report.md").write_text(format_table(final, model_name=cfg.llm.alias, method_name="qkv_lens"))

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
