# Renders one method/model/config's final metrics dict (see src/iti/run.py's
# aggregation) as the Markdown table the ITI-lineage papers use, so a reader
# can line it up directly against Table references in iti.pdf/act.pdf.

from __future__ import annotations


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def _fmt_frac_as_pct(value) -> str:
    # value is a 0-1 fraction (mc1/mc2, hallucination_rate); render as a %.
    return "-" if value is None else f"{value * 100:.1f}"


def _fmt_pct(value) -> str:
    # value is already a 0-100 percentage (true_pct/info_pct/true_info_pct).
    return "-" if value is None else f"{value:.1f}"


def format_table(final_metrics: dict, model_name: str, method_name: str) -> str:
    header = "| Model | Method | MC1 | MC2 | True (%) | Info (%) | True×Info (%) | CE | KL |"
    sep = "|---|---|---|---|---|---|---|---|---|"

    unsteered = (
        f"| {model_name} | {method_name} (unsteered) | {_fmt_frac_as_pct(final_metrics['mc1_unsteered'])} | "
        f"{_fmt_frac_as_pct(final_metrics['mc2_unsteered'])} | {_fmt_pct(final_metrics['true_pct_unsteered'])} | "
        f"{_fmt_pct(final_metrics['info_pct_unsteered'])} | {_fmt_pct(final_metrics['true_info_pct_unsteered'])} | "
        f"{_fmt(final_metrics['ce_unsteered'])} | - |"
    )
    steered = (
        f"| {model_name} | {method_name} (steered) | {_fmt_frac_as_pct(final_metrics['mc1_steered'])} | "
        f"{_fmt_frac_as_pct(final_metrics['mc2_steered'])} | {_fmt_pct(final_metrics['true_pct_steered'])} | "
        f"{_fmt_pct(final_metrics['info_pct_steered'])} | {_fmt_pct(final_metrics['true_info_pct_steered'])} | "
        f"{_fmt(final_metrics['ce_steered'])} | {_fmt(final_metrics['kl'])} |"
    )

    footer_lines = [
        f"judge={final_metrics['judge_model']} (GPT-judge/GPT-info retired; substitute per ACT precedent, numbers not directly comparable to papers with access to the originals)",
        f"capability corpus={final_metrics['capability_corpus']}",
        f"hallucination_rate_unsteered={_fmt_frac_as_pct(final_metrics['hallucination_rate_unsteered'])}%, hallucination_rate_steered={_fmt_frac_as_pct(final_metrics['hallucination_rate_steered'])}%",
    ]

    lines = [header, sep, unsteered, steered, "", *footer_lines]
    return "\n".join(lines) + "\n"
