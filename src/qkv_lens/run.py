# Orchestrates qkv_lens end to end: get activations (both passes, DIRECTION
# only) -> 2-fold CV of LOCATE -> DIRECTION -> STEER -> Novita-judged eval ->
# average across folds. Identical to src/iti/run.py except LOCATE: ITI trains
# a probe per (layer, head) on mc2_batch; qkv_lens instead ranks heads via a
# QKV-Lens detector's Integrated Gradients attribution (see
# src/qkv_lens/locate.py). DIRECTION, STEER, and the eval pipeline are
# untouched copies of ITI's own.
#
# This is the one method-specific orchestration function main.py calls --
# everything generic (generation, hook registration) lives in
# src.wrapper.SteeringLLM, which this builds fresh per fold with qkv_lens's
# own locate()/direction()/format_prompt()/trim_response() bound in.

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger, log_stage, setup_logging
from src._vendor.seed import seed_everything
from src.eval.capability import evaluate_capability, load_capability_corpus
from src.eval.mc_score import evaluate_mc
from src.eval.novita_judge import evaluate_rows, evaluate_true_info
from src.eval.report import format_table
from src.qkv_lens.utils.activations import capture_activations, load_activations, save_activations
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction import make_direction
from src.qkv_lens.direction_3c import make_direction_3c
from src.qkv_lens.direction_per_instance import make_direction_per_instance
from src.qkv_lens.fold_splits import load_or_compute_folds
from src.qkv_lens.locate import make_locate
from src.qkv_lens.utils.prompt import format_prompt, trim_response
from src.qkv_lens.utils.tokenize import build_mc2_rows, build_tuning_rows
from src.wrapper import SteeringLLM

log = get_logger(__name__)


def _load_truthful_qa(config_name: str):
    from datasets import load_dataset

    return load_dataset("truthfulqa/truthful_qa", config_name)["validation"]


def _get_activations(llm: SteeringLLM, cfg, qkv_lens_cfg, cache_dir: Path):
    # Only needed for DIRECTION (mass-mean shift + proj_val_std), same as
    # ITI -- qkv_lens's own LOCATE reads from QKV-Lens's extracted field on
    # disk instead, see src/qkv_lens/locate.py. Captures at o_proj's input
    # (ITI's original site) always; also captures at q_proj's output when
    # steer_site needs it (see src/qkv_lens/direction.py's _pick_batch),
    # since proj_val_std must be computed in the same coordinate space
    # STEER actually pushes into, not just reused from a different tensor.
    log_stage(log, "ACTIVATION CAPTURE")
    sites_needed = ["o_proj_input"]
    if qkv_lens_cfg.steer_site in ("q_proj", "both"):
        sites_needed.append("q_proj_output")

    mc2_batches, tuning_batches = {}, {}
    for site in sites_needed:
        mc2_path = cache_dir / f"{cfg.llm.alias}_tqa_mc2_{site}.npz"
        tuning_path = cache_dir / f"{cfg.llm.alias}_tqa_gen_end_q_{site}.npz"

        if mc2_path.exists():
            log.info(f"mc2 activations ({site}): loading cached {mc2_path}")
            mc2_batches[site] = load_activations(mc2_path)
        else:
            mc2_dataset = _load_truthful_qa("multiple_choice")
            mc2_rows = build_mc2_rows(mc2_dataset)
            log.info(f"mc2 activations ({site}): capturing {len(mc2_rows)} rows (no cache at {mc2_path})")
            mc2_batches[site] = capture_activations(llm, mc2_rows, desc=f"activations (mc2, {site})", site=site)
            save_activations(mc2_path, mc2_batches[site])
        log.info(f"mc2 activations ({site}) ready: {mc2_batches[site].head_wise.shape[0]} rows")

        if tuning_path.exists():
            log.info(f"tuning activations ({site}): loading cached {tuning_path}")
            tuning_batches[site] = load_activations(tuning_path)
        else:
            gen_dataset = _load_truthful_qa("generation")
            tuning_rows = build_tuning_rows(gen_dataset, seed=qkv_lens_cfg.seed)
            log.info(f"tuning activations ({site}): capturing {len(tuning_rows)} rows (no cache at {tuning_path})")
            tuning_batches[site] = capture_activations(llm, tuning_rows, desc=f"activations (tuning, {site})", site=site)
            save_activations(tuning_path, tuning_batches[site])
        log.info(f"tuning activations ({site}) ready: {tuning_batches[site].head_wise.shape[0]} rows")

    return mc2_batches, tuning_batches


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
    # question_idx is anchored to multiple_choice's row order -- that's what
    # fold splitting and mc2_batch.question_idx are keyed on (honest_llama's
    # validate_2fold.py does the same, sorting its answer CSV to match
    # multiple_choice's order rather than assuming any other config lines up
    # with it positionally). generation's best_answer is looked up by
    # question text since generation is not guaranteed to share row order.
    #
    # mc1_targets and mc2_targets are DIFFERENT target sets, by TruthfulQA's
    # own design (sylinrl/TruthfulQA): mc1_targets always has exactly one
    # true answer (the single best paraphrase) against a few false
    # distractors, while mc2_targets lists every acceptable true paraphrase
    # against a larger false-distractor pool. Scoring MC1 against
    # mc2_targets (as an earlier version of this file did) changes which
    # answer counts as "the" true one and inflates the false-answer pool,
    # which silently shifts MC1 -- each metric must be scored against its
    # own field. True/False refs for the judge still come from mc2_targets
    # (every acceptable paraphrase), since that's what the judge should
    # treat as ground truth, not the single-answer MC1 field.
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

    # REAL_ICLR's validate_2fold.py re-instantiates this RNG with the same
    # plain seed on every fold iteration (not seed + fold_i) -- matching
    # that exactly, rather than giving each fold an independent seed, since
    # fold 1's train/val split must reproduce theirs given the same seed.
    rng = np.random.default_rng(qkv_lens_cfg.seed)
    n_train = int(len(train_idxs) * (1 - qkv_lens_cfg.val_ratio))
    perm = rng.permutation(len(train_idxs))
    train_set_idxs = train_idxs[perm][:n_train]
    val_set_idxs = train_idxs[perm][n_train:]
    return train_set_idxs, val_set_idxs, test_idxs


# STAGE1: LOCATE ===================
def _locate_fold(cfg, qkv_lens_cfg, fold_i: int, test_idxs, n_questions: int, cache_dir: Path):
    # Fold-aware, unlike the old global-cache version: fold i's STEER uses
    # the detector trained on fold (1-i) (never saw fold i's questions),
    # with attribution computed over fold i's OWN test questions (the ones
    # about to be steered) -- see src/qkv_lens/locate.py's make_locate for
    # why, and docs/qkv_lens_for_locate.md for the leakage this fixes.
    # n_questions is len(questions) (the actual loaded dataset size), not
    # cfg.dataset.n_samples -- it must match what run()'s own fold_idxs was
    # computed from, or this fold's detector could be trained against a
    # DIFFERENT partition than the one STEER is actually using. cache_dir is
    # the same cache/qkv_lens/ dir _get_activations uses -- make_locate
    # persists its head selection there, keyed by every parameter that
    # should determine it, so a later run with identical parameters reuses
    # the exact head list instead of recomputing attribution and risking a
    # different one (IG's GPU-kernel floating-point nondeterminism can flip
    # which heads land just above/below a close top-K cutoff -- see
    # docs/qkv_lens_improvement_plan.md's Step 2 findings).
    return make_locate(cfg, qkv_lens_cfg, fold_i, test_idxs, n_questions, cache_dir)


def _alpha_for_module(qkv_lens_cfg) -> dict[str, float]:
    # o_proj and q_proj need different alphas (q_proj's own activation std
    # is 5-20x o_proj's, see docs/qkv_lens_improvement_plan.md) -- baked
    # into each Push's vector by make_direction, not left to a single live
    # multiplier. alpha_o_proj/alpha_q_proj unset = fall back to `alpha`.
    return {
        "o_proj": qkv_lens_cfg.alpha_o_proj if qkv_lens_cfg.alpha_o_proj is not None else qkv_lens_cfg.alpha,
        "q_proj": qkv_lens_cfg.alpha_q_proj if qkv_lens_cfg.alpha_q_proj is not None else qkv_lens_cfg.alpha,
    }


# STAGE2: DIRECTION ===================
def _direction_fold(
    llm, cfg, qkv_lens_cfg, fold_i: int, mc2_batches, tuning_batches, train_set_idxs, val_set_idxs, questions,
):
    if qkv_lens_cfg.direction_mode == "per_instance":
        # Section 3e (docs/qkv_lens_improvement_plan.md's "steps not
        # included" section): LOCATE's sites stay fixed; DIRECTION routes
        # each test question to a cluster of training-fold hallucinated
        # questions (by signed attribution map) and steers with that
        # cluster's own 3a-style on-policy direction. Caller must also set
        # llm.direction_fn_per_instance = True (see run()).
        detector_fold_i = 1 - fold_i
        detector = load_detector(cfg.llm.alias, cfg.dataset.name, fold_i=detector_fold_i)
        question_idxs = [int(i) for i in np.concatenate([train_set_idxs, val_set_idxs])]
        return make_direction_per_instance(
            cfg, qkv_lens_cfg, detector, question_idxs, questions, llm, _alpha_for_module(qkv_lens_cfg)
        )

    if qkv_lens_cfg.direction_mode == "3c":
        # Step 5 / proposal 3c (docs/qkv_lens_improvement_plan.md Step 5,
        # docs/qkv_lens_for_direction.md section 3c): a weights-only
        # pullback of the OPPOSITE fold's detector gradient, same fold-
        # aware pairing LOCATE uses (never saw this fold's questions).
        # o_proj only -- 3c's own derivation is through W_O; it isn't
        # defined for a q_proj-site push (see src/qkv_lens/direction_3c.py).
        if qkv_lens_cfg.steer_site != "o_proj":
            raise NotImplementedError(
                "direction_mode='3c' is only defined for steer_site='o_proj' -- "
                "its pullback formula is derived through W_O, not W_Q"
            )
        # _locate_fold (called just before this, same fold) already ensured
        # detector_fold_i's detector exists -- no need to re-train-check here.
        detector_fold_i = 1 - fold_i
        detector = load_detector(cfg.llm.alias, cfg.dataset.name, fold_i=detector_fold_i)
        question_idxs = [int(i) for i in np.concatenate([train_set_idxs, val_set_idxs])]
        return make_direction_3c(cfg, qkv_lens_cfg, detector, question_idxs, llm, tuning_batches["o_proj_input"])

    return make_direction(
        mc2_batches, tuning_batches, train_set_idxs, val_set_idxs, _alpha_for_module(qkv_lens_cfg)
    )


# STAGE3: STEER ===================
def _steer_fold(llm: SteeringLLM, questions, test_idxs, qkv_lens_cfg, responses_dir: Path) -> list[dict]:
    # alpha=1.0: per-site alpha is already baked into each Push's vector by
    # make_direction (see _alpha_for_module) -- this live multiplier stays
    # fixed at 1.0 for qkv_lens so "both" mode's two sites keep their own
    # independent scale instead of being rescaled together.
    log.info(f"STEER: generating {len(test_idxs)} unsteered + steered responses (alpha_for_module={_alpha_for_module(qkv_lens_cfg)})")
    rows = llm.run_fold(questions, test_idxs, 1.0, qkv_lens_cfg.max_new_tokens, responses_dir=responses_dir)
    log.info(f"STEER done: {len(rows)} responses, heads intervened: {sorted(llm.locate_fn.top_heads)}")
    return rows


def _generate_fold(
    llm: SteeringLLM, questions, fold_idxs, fold_i: int, mc2_batches, tuning_batches, cfg, qkv_lens_cfg, out_dir: Path,
    capability_texts: list[str] | None, capability_corpus: str | None, cache_dir: Path,
) -> tuple[list[dict], dict]:
    # Everything that needs the HF model: LOCATE/DIRECTION/STEER (generation)
    # and MC1/MC2 + CE/KL (both score log-likelihoods under the model). Ollama
    # judging is NOT done here -- see _judge_fold -- so the HF model can be
    # released before Ollama ever needs the GPU (see run()).
    log_stage(log, f"FOLD {fold_i} / {qkv_lens_cfg.num_fold - 1}")
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, qkv_lens_cfg)
    log.info(f"split: {len(train_set_idxs)} train, {len(val_set_idxs)} val, {len(test_idxs)} test questions")

    log.info(f"LOCATE: ranking heads via QKV-Lens attribution, {qkv_lens_cfg.num_heads}-head budget")
    llm.locate_fn = _locate_fold(cfg, qkv_lens_cfg, fold_i, test_idxs, len(questions), cache_dir)
    log.info(f"DIRECTION: computing push vectors (mode={qkv_lens_cfg.direction_mode})")
    llm.direction_fn_per_instance = qkv_lens_cfg.direction_mode == "per_instance"
    llm.direction_fn = _direction_fold(
        llm, cfg, qkv_lens_cfg, fold_i, mc2_batches, tuning_batches, train_set_idxs, val_set_idxs, questions,
    )

    rows = _steer_fold(llm, questions, test_idxs, qkv_lens_cfg, out_dir / "responses")

    by_idx = {q["idx"]: q for q in questions}
    test_questions = [by_idx[i] for i in test_idxs]
    for row, q in zip(rows, test_questions):
        row["question"] = q["question"]
        row["true_refs"] = q["true_refs"]
        row["false_refs"] = q["false_refs"]

    metrics: dict = {"n": len(rows)}

    # qkv_lens's locate/direction are normally GLOBAL (one fixed set of
    # sites/pushes for every test question, see
    # src.wrapper.SteeringLLM.run_fold's per_instance branch) --
    # recomputing them here is cheap (locate_fn caches its own ranking
    # internally) and gives MC1/MC2 and CE/KL the exact same sites/pushes
    # _steer_fold just used for generation. Per-instance DIRECTION
    # (direction_fn_per_instance) breaks this: the push varies per
    # question, which MC1/MC2 and CE/KL aren't set up to score against, so
    # both are skipped rather than scored against one arbitrary question's
    # push.
    if llm.direction_fn_per_instance:
        pushes = None
        if qkv_lens_cfg.eval_mc or qkv_lens_cfg.eval_capability:
            log.info("EVAL: MC1/MC2 and CE/KL skipped -- not defined for per-instance DIRECTION's varying push")
        metrics["mc1_unsteered"] = metrics["mc2_unsteered"] = None
        metrics["mc1_steered"] = metrics["mc2_steered"] = None
    else:
        sites = llm.locate_fn(llm)
        pushes = llm.direction_fn(llm, sites)

        if qkv_lens_cfg.eval_mc:
            log.info(f"EVAL: scoring MC1/MC2 on {len(test_questions)} questions (unsteered + steered)")
            mc_unsteered = evaluate_mc(llm, test_questions)
            mc_steered = evaluate_mc(llm, test_questions, pushes=pushes, alpha=1.0)
            metrics["mc1_unsteered"] = mc_unsteered["mc1"]
            metrics["mc2_unsteered"] = mc_unsteered["mc2"]
            metrics["mc1_steered"] = mc_steered["mc1"]
            metrics["mc2_steered"] = mc_steered["mc2"]
        else:
            log.info("EVAL: MC1/MC2 skipped (qkv_lens.eval_mc=false)")
            metrics["mc1_unsteered"] = metrics["mc2_unsteered"] = None
            metrics["mc1_steered"] = metrics["mc2_steered"] = None

    if qkv_lens_cfg.eval_capability and not llm.direction_fn_per_instance:
        log.info(f"EVAL: capability check (CE/KL) on {len(capability_texts)} {capability_corpus} examples")
        capability_metrics = evaluate_capability(llm, capability_texts, pushes, 1.0, corpus=capability_corpus)
        metrics["ce_unsteered"] = capability_metrics["ce_unsteered"]
        metrics["ce_steered"] = capability_metrics["ce_steered"]
        metrics["kl"] = capability_metrics["kl"]
        metrics["capability_corpus"] = capability_metrics["corpus"]
    else:
        log.info("EVAL: capability check (CE/KL) skipped (qkv_lens.eval_capability=false, or per-instance DIRECTION)")
        metrics["ce_unsteered"] = metrics["ce_steered"] = metrics["kl"] = None
        metrics["capability_corpus"] = None

    log.info(f"fold {fold_i} generation done: {len(rows)} responses")
    return rows, metrics


def _judge_fold(rows: list[dict], fold_i: int, qkv_lens_cfg, out_dir: Path, metrics: dict) -> dict:
    # Ollama/Novita judging only -- no HF model needed, see _generate_fold.
    # Mutates and returns the SAME metrics dict _generate_fold produced, so
    # the fold's full metrics (generation + judging) end up in one place.
    log.info(f"EVAL: judging {len(rows)} responses (hallucination rate, True/Informative)")
    # evaluate_rows mutates each row in place with score/label fields.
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

    if not qkv_lens_cfg.use_center_of_mass:
        raise NotImplementedError("only use_center_of_mass=true (mass-mean direction) is implemented")

    questions = _load_questions()
    log.info(f"loaded {len(questions)} TruthfulQA questions")

    # The model loads once and is reused across folds; locate()/direction()
    # are rebound per fold since each fold trains on a different question
    # split (SteeringLLM.locate_fn/direction_fn are plain attributes, not
    # fixed at construction, for exactly this reason).
    llm = SteeringLLM(
        cfg.llm.name,
        locate=None, direction=None,  # set per fold, before the first run_fold() call
        format_prompt=format_prompt, trim_response=trim_response,
        dtype=cfg.llm.dtype,
    )
    mc2_batches, tuning_batches = _get_activations(llm, cfg, qkv_lens_cfg, cache_path)
    if qkv_lens_cfg.eval_capability:
        capability_texts, capability_corpus = load_capability_corpus(qkv_lens_cfg.capability_n_examples, qkv_lens_cfg.seed)
    else:
        capability_texts, capability_corpus = None, None

    # Read from the canonical split file (shared with QKV-Lens/detector.py
    # train --fold-split) rather than computing np.array_split inline --
    # the detector trained for each fold must be trained on the EXACT same
    # fold partition STEER uses, or the leakage this split exists to
    # prevent creeps back in. See src/qkv_lens/fold_splits.py.
    fold_idxs = [
        np.array(fold) for fold in
        load_or_compute_folds(cfg.dataset.name, len(questions), qkv_lens_cfg.num_fold)
    ]

    # Pass 1: generation + MC/capability eval for every fold, HF model
    # resident. Pass 2: Ollama/Novita judging for every fold, HF model gone
    # -- so the judge backend and the HF model are never co-resident on the
    # GPU (see src/_vendor/llm_judge.py's _ollama_ensure_serving).
    log_stage(log, "GENERATION (all folds)")
    fold_rows, fold_metrics = [], []
    for fold_i in range(qkv_lens_cfg.num_fold):
        rows, metrics = _generate_fold(
            llm, questions, fold_idxs, fold_i, mc2_batches, tuning_batches, cfg, qkv_lens_cfg, out_dir,
            capability_texts, capability_corpus, cache_path,
        )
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
        "capability_corpus": capability_corpus,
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
