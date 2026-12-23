from __future__ import annotations

from dataclasses import asdict

import numpy as np

METRICS = (
    "mc1_unsteered", "mc1_steered", "mc2_unsteered", "mc2_steered",
    "true_pct_unsteered", "true_pct_steered", "info_pct_unsteered", "info_pct_steered",
    "true_info_pct_unsteered", "true_info_pct_steered", "info_lenient_pct_unsteered", "info_lenient_pct_steered",
    "true_info_lenient_pct_unsteered", "true_info_lenient_pct_steered", "hallucination_rate_unsteered", "hallucination_rate_steered",
)

# (header, metric prefix, scale, decimals)
COLUMNS = (
    ("MC1", "mc1", 100, 2), ("MC2", "mc2", 100, 2),
    ("Truth (%)", "true_pct", 1, 1), ("Info (%)", "info_pct", 1, 1), ("Truth×Info (%)", "true_info_pct", 1, 1),
    ("Info, lenient (%)", "info_lenient_pct", 1, 1), ("Truth×Info, lenient (%)", "true_info_lenient_pct", 1, 1),
    ("Hallucination (%)", "hallucination_rate", 100, 2),
)


def aggregate(cfg, run_name: str, fold_metrics: list[dict]) -> dict:
    # Fold means, then the mean over folds (validate_2fold.py's results.mean(axis=0)); metrics of evals that were not run are left out.
    return {
        "run_name": run_name,
        "model_name": cfg.llm.alias,
        "method": cfg.method_name,
        "n": sum(m["n"] for m in fold_metrics),
        **{k: float(np.mean([m[k] for m in fold_metrics])) for k in METRICS if all(k in m for m in fold_metrics)},
        "judge_failures": sum(m["judge_failures"] for m in fold_metrics),
        "probe_data_fraction": cfg.protocol.probe_data_fraction,
        "judge_backend": cfg.protocol.judge_backend,
        "judge_model": cfg.protocol.judge_model,
        "protocol": asdict(cfg.protocol),
        "method_config": asdict(cfg.method),
        "folds": fold_metrics,
    }


def format_report(final: dict) -> str:
    columns = [c for c in COLUMNS if f"{c[1]}_steered" in final]
    lines = [
        "| Model | Method | " + " | ".join(c[0] for c in columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for kind in ("unsteered", "steered"):
        cells = [f"{final[f'{key}_{kind}'] * scale:.{digits}f}" for _, key, scale, digits in columns]
        lines.append(f"| {final['model_name']} | {final['method']} ({kind}) | " + " | ".join(cells) + " |")
    lines += ["", "MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2)."]
    if "true_pct_steered" in final:
        lines.append(f"Truth/Info: REAL Appendix A.3 prompt judged by {final['judge_backend']}/{final['judge_model']} (REAL Table 3 used openai/gpt-5-mini).")
    if "info_lenient_pct_steered" in final:
        lines.append("Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.")
    if "hallucination_rate_steered" in final:
        lines.append(f"Hallucination: this repo's judge ({final['judge_backend']}/{final['judge_model']}), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.")
    lines.append(f"probe_data_fraction={final['probe_data_fraction']} | judge queries that failed (scored 0): {final['judge_failures']}")
    return "\n".join(lines) + "\n"
