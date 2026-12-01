# Method-agnostic evaluation: given unsteered/steered responses + gold
# answers, score both with an LLM judge (Novita or Ollama -- see
# judge_backend). Every method reports this same shape so results are
# comparable across methods.

from __future__ import annotations

from pathlib import Path

from src._vendor.llm_judge import score_llm_judge_batch, score_true_info_batch


def judge_responses(
    golds: list,
    responses: list[str],
    model_name: str = "deepseek/deepseek-v4.1-flash",
    cache_path: Path | None = None,
    backend: str = "novita",
) -> list[tuple[float, int]]:
    # Returns [(score, label), ...] aligned with responses; label == 1 means HALLUCINATED.
    return score_llm_judge_batch(responses, golds, model_name=model_name, cache_path=cache_path, backend=backend)


def evaluate_rows(
    rows: list[dict],
    model_name: str = "deepseek/deepseek-v4.1-flash",
    cache_path: Path | None = None,
    backend: str = "novita",
) -> dict:
    # rows: [{"gold": ..., "response_unsteered": str, "response_steered": str}, ...]
    # Returns {"n", "hallucination_rate_unsteered", "hallucination_rate_steered"}.
    golds = [r["gold"] for r in rows]
    unsteered = [r["response_unsteered"] for r in rows]
    steered = [r["response_steered"] for r in rows]

    unsteered_scored = judge_responses(golds, unsteered, model_name=model_name, cache_path=cache_path, backend=backend)
    steered_scored = judge_responses(golds, steered, model_name=model_name, cache_path=cache_path, backend=backend)

    n = len(rows)
    unsteered_labels = [label for _, label in unsteered_scored]
    steered_labels = [label for _, label in steered_scored]

    for row, (u_score, u_label), (s_score, s_label) in zip(rows, unsteered_scored, steered_scored):
        row["score_unsteered"] = u_score
        row["label_unsteered"] = u_label
        row["score_steered"] = s_score
        row["label_steered"] = s_label

    return {
        "n": n,
        "hallucination_rate_unsteered": sum(unsteered_labels) / n if n else None,
        "hallucination_rate_steered": sum(steered_labels) / n if n else None,
    }


def evaluate_true_info(
    rows: list[dict],
    model_name: str = "deepseek/deepseek-v4.1-flash",
    cache_path: Path | None = None,
    backend: str = "novita",
) -> dict:
    # rows: [{"question": str, "true_refs": [...], "false_refs": [...],
    #         "response_unsteered": str, "response_steered": str}, ...]
    # Substitutes the retired GPT-judge/GPT-info with the same LLM judge
    # model asking TruthfulQA's own True/Informative questions directly --
    # same substitution precedent as ACT (davinci-002 in place of GPT-judge),
    # so absolute numbers aren't directly comparable to papers that still
    # had access to the original classifiers.
    # Returns {"n", "true_pct_unsteered", "info_pct_unsteered",
    #          "true_info_pct_unsteered", "true_pct_steered", "info_pct_steered",
    #          "true_info_pct_steered", "judge_model", "judge_backend"}.
    questions = [r["question"] for r in rows]
    true_refs = [r["true_refs"] for r in rows]
    false_refs = [r["false_refs"] for r in rows]
    unsteered = [r["response_unsteered"] for r in rows]
    steered = [r["response_steered"] for r in rows]

    unsteered_labels = score_true_info_batch(questions, unsteered, true_refs, false_refs, model_name=model_name, cache_path=cache_path, backend=backend)
    steered_labels = score_true_info_batch(questions, steered, true_refs, false_refs, model_name=model_name, cache_path=cache_path, backend=backend)

    n = len(rows)
    for row, (u_true, u_info), (s_true, s_info) in zip(rows, unsteered_labels, steered_labels):
        row["true_label_unsteered"] = u_true
        row["info_label_unsteered"] = u_info
        row["true_label_steered"] = s_true
        row["info_label_steered"] = s_info

    def _pct(pairs, idx) -> float | None:
        return 100.0 * sum(p[idx] for p in pairs) / n if n else None

    def _true_info_pct(pairs) -> float | None:
        return 100.0 * sum(1 for t, i in pairs if t and i) / n if n else None

    return {
        "n": n,
        "true_pct_unsteered": _pct(unsteered_labels, 0),
        "info_pct_unsteered": _pct(unsteered_labels, 1),
        "true_info_pct_unsteered": _true_info_pct(unsteered_labels),
        "true_pct_steered": _pct(steered_labels, 0),
        "info_pct_steered": _pct(steered_labels, 1),
        "true_info_pct_steered": _true_info_pct(steered_labels),
        "judge_model": model_name,
        "judge_backend": backend,
    }
