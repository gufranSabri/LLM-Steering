# Method-agnostic evaluation: given unsteered/steered responses + gold
# answers, score both with the Novita LLM judge. Every method reports this
# same shape so results are comparable across methods.

from __future__ import annotations

from pathlib import Path

from src._vendor.llm_judge import score_llm_judge_batch


def judge_responses(
    golds: list,
    responses: list[str],
    model_name: str = "deepseek/deepseek-v4-pro",
    cache_path: Path | None = None,
) -> list[tuple[float, int]]:
    # Returns [(score, label), ...] aligned with responses; label == 1 means HALLUCINATED.
    return score_llm_judge_batch(responses, golds, model_name=model_name, cache_path=cache_path)


def evaluate_rows(
    rows: list[dict],
    model_name: str = "deepseek/deepseek-v4-pro",
    cache_path: Path | None = None,
) -> dict:
    # rows: [{"gold": ..., "response_unsteered": str, "response_steered": str}, ...]
    # Returns {"n", "hallucination_rate_unsteered", "hallucination_rate_steered"}.
    golds = [r["gold"] for r in rows]
    unsteered = [r["response_unsteered"] for r in rows]
    steered = [r["response_steered"] for r in rows]

    unsteered_scored = judge_responses(golds, unsteered, model_name=model_name, cache_path=cache_path)
    steered_scored = judge_responses(golds, steered, model_name=model_name, cache_path=cache_path)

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
