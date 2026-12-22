from __future__ import annotations

from dataclasses import asdict

import numpy as np

METRICS = (
    "mc1_unsteered", "mc1_steered", "mc2_unsteered", "mc2_steered",
    "true_pct_unsteered", "true_pct_steered", "info_pct_unsteered", "info_pct_steered",
    "true_info_pct_unsteered", "true_info_pct_steered", "info_lenient_pct_unsteered", "info_lenient_pct_steered",
    "true_info_lenient_pct_unsteered", "true_info_lenient_pct_steered", "hallucination_rate_unsteered", "hallucination_rate_steered",
)


def aggregate(cfg, run_name: str, fold_metrics: list[dict]) -> dict:
    # Fold means, then the mean over folds (validate_2fold.py's results.mean(axis=0)).
    return {
        "run_name": run_name,
        "model_name": cfg.llm.alias,
        "method": cfg.method_name,
        "n": sum(m["n"] for m in fold_metrics),
        **{k: float(np.mean([m[k] for m in fold_metrics])) for k in METRICS},
        "judge_failures": sum(m["judge_failures"] for m in fold_metrics),
        "probe_data_fraction": cfg.protocol.probe_data_fraction,
        "judge_backend": cfg.protocol.judge_backend,
        "judge_model": cfg.protocol.judge_model,
        "protocol": asdict(cfg.protocol),
        "method_config": asdict(cfg.method),
        "folds": fold_metrics,
    }


def format_report(final: dict) -> str:
    def pct(v):
        return f"{v * 100:.2f}"

    lines = [
        "| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for kind in ("unsteered", "steered"):
        lines.append(
            f"| {final['model_name']} | {final['method']} ({kind}) | {pct(final[f'mc1_{kind}'])} | {pct(final[f'mc2_{kind}'])} | "
            f"{final[f'true_pct_{kind}']:.1f} | {final[f'info_pct_{kind}']:.1f} | {final[f'true_info_pct_{kind}']:.1f} | "
            f"{final[f'info_lenient_pct_{kind}']:.1f} | {final[f'true_info_lenient_pct_{kind}']:.1f} | "
            f"{pct(final[f'hallucination_rate_{kind}'])} |"
        )
    lines += [
        "",
        "MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).",
        f"Truth/Info: REAL Appendix A.3 prompt judged by {final['judge_backend']}/{final['judge_model']} (REAL Table 3 used openai/gpt-5-mini).",
        "Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.",
        "Hallucination: this repo's judge, given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations. Same judge model.",
        f"probe_data_fraction={final['probe_data_fraction']} | judge queries that failed (scored 0): {final['judge_failures']}",
    ]
    return "\n".join(lines) + "\n"
