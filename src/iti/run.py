# Orchestrates ITI end to end: get activations (both passes) -> 2-fold CV of
# LOCATE -> DIRECTION -> STEER -> Novita-judged eval -> average across folds.
# Ported from honest_llama/get_activations/get_activations.py (stage 1) and
# honest_llama/validation/validate_2fold.py (stages 2-3), with GPT-judge/
# info/MC1/MC2 replaced by src.eval.novita_judge (see configs/iti.yaml).
#
# This is the one method-specific orchestration function main.py calls --
# everything generic (generation, hook registration) lives in
# src.wrapper.SteeringLLM, which this builds fresh per fold with ITI's own
# locate()/direction()/format_prompt()/trim_response() bound in.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src._vendor.seed import seed_everything
from src.eval.novita_judge import evaluate_rows
from src.iti.utils.activations import capture_activations, load_activations, save_activations
from src.iti.direction import make_direction
from src.iti.locate import make_locate
from src.iti.utils.prompt import format_prompt, trim_response
from src.iti.utils.tokenize import build_mc2_rows, build_tuning_rows
from src.wrapper import SteeringLLM


def _get_activations(llm: SteeringLLM, cfg, iti_cfg, cache_dir: Path):
    from datasets import load_dataset

    mc2_path = cache_dir / f"{cfg.llm.alias}_tqa_mc2.npz"
    tuning_path = cache_dir / f"{cfg.llm.alias}_tqa_gen_end_q.npz"

    if mc2_path.exists():
        mc2_batch = load_activations(mc2_path)
    else:
        mc2_dataset = load_dataset("truthful_qa", "multiple_choice")["validation"]
        mc2_rows = build_mc2_rows(mc2_dataset)
        mc2_batch = capture_activations(llm, mc2_rows, desc="activations (mc2)")
        save_activations(mc2_path, mc2_batch)

    if tuning_path.exists():
        tuning_batch = load_activations(tuning_path)
    else:
        gen_dataset = load_dataset("truthful_qa", "generation")["validation"]
        tuning_rows = build_tuning_rows(gen_dataset, seed=iti_cfg.seed)
        tuning_batch = capture_activations(llm, tuning_rows, desc="activations (tuning)")
        save_activations(tuning_path, tuning_batch)

    return mc2_batch, tuning_batch


def _load_questions() -> list[dict]:
    from datasets import load_dataset

    mc2_dataset = load_dataset("truthful_qa", "multiple_choice")["validation"]
    gen_dataset = load_dataset("truthful_qa", "generation")["validation"]
    if list(mc2_dataset["question"]) != list(gen_dataset["question"]):
        raise ValueError(
            "truthful_qa's multiple_choice and generation configs disagree on question "
            "order -- question_idx would not line up between the two activation passes."
        )
    return [
        {"idx": i, "question": gen_dataset[i]["question"], "gold": [gen_dataset[i]["best_answer"]]}
        for i in range(len(gen_dataset))
    ]


def _split_fold(questions: list[dict], fold_idxs, fold_i: int, iti_cfg):
    train_idxs = np.concatenate([fold_idxs[j] for j in range(iti_cfg.num_fold) if j != fold_i])
    test_idxs = fold_idxs[fold_i]

    rng = np.random.default_rng(iti_cfg.seed + fold_i)
    n_train = int(len(train_idxs) * (1 - iti_cfg.val_ratio))
    train_set_idxs = rng.choice(train_idxs, size=n_train, replace=False)
    val_set_idxs = np.array([x for x in train_idxs if x not in set(train_set_idxs)])
    return train_set_idxs, val_set_idxs, test_idxs


# STAGE1: LOCATE ===================
def _locate_fold(mc2_batch, train_set_idxs, val_set_idxs, iti_cfg):
    return make_locate(mc2_batch, train_set_idxs, val_set_idxs, iti_cfg.num_heads, iti_cfg.seed)


# STAGE2: DIRECTION ===================
def _direction_fold(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs):
    return make_direction(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs)


# STAGE3: STEER ===================
def _steer_fold(llm: SteeringLLM, questions, test_idxs, iti_cfg) -> list[dict]:
    rows = llm.run_fold(questions, test_idxs, iti_cfg.alpha, iti_cfg.max_new_tokens)
    print(f"heads intervened: {sorted(llm.locate_fn.top_heads)}")
    return rows


def _run_fold(llm: SteeringLLM, questions, fold_idxs, fold_i: int, mc2_batch, tuning_batch, iti_cfg, out_dir: Path) -> dict:
    print(f"=== fold {fold_i} ===")
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, iti_cfg)

    llm.locate_fn = _locate_fold(mc2_batch, train_set_idxs, val_set_idxs, iti_cfg)
    llm.direction_fn = _direction_fold(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs)

    rows = _steer_fold(llm, questions, test_idxs, iti_cfg)

    # evaluate_rows mutates each row in place with score/label fields.
    metrics = evaluate_rows(rows, model_name=iti_cfg.judge_model, cache_path=out_dir / "judge_cache.jsonl")
    _write_rows(out_dir / f"fold_{fold_i}_responses.jsonl", rows)
    print(f"fold {fold_i}: {metrics}")
    return metrics


def run(cfg, iti_cfg, run_name: str, cache_dir: str) -> None:
    seed_everything(iti_cfg.seed)

    out_dir = Path(cfg.runs_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    if not iti_cfg.use_center_of_mass:
        raise NotImplementedError("only use_center_of_mass=true (mass-mean direction) is implemented")

    questions = _load_questions()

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
    mc2_batch, tuning_batch = _get_activations(llm, cfg, iti_cfg, cache_path)

    fold_idxs = np.array_split(np.arange(len(questions)), iti_cfg.num_fold)
    fold_metrics = [
        _run_fold(llm, questions, fold_idxs, fold_i, mc2_batch, tuning_batch, iti_cfg, out_dir)
        for fold_i in range(iti_cfg.num_fold)
    ]

    final = {
        "n": sum(m["n"] for m in fold_metrics),
        "hallucination_rate_unsteered": float(np.mean([m["hallucination_rate_unsteered"] for m in fold_metrics])),
        "hallucination_rate_steered": float(np.mean([m["hallucination_rate_steered"] for m in fold_metrics])),
        "folds": fold_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
