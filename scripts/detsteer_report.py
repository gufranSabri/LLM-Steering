# Rewrites docs/detsteer_results.md from runs/detsteer_*/metrics.json, next to the unsteered model and REAL-LoFiT judged by the current judge.

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.protocol.judge import cached_hallucination

MODEL = "llama2_7b_chat"
RUNS = Path("runs")
DOC = Path("docs/detsteer_results.md")
JUDGE = ("qwen3.8:27b", "ollama")
VARIANTS = [
    ("heads", "1", "LoFiT on the 32 heads whose outputs best separate the model's own hallucinations (per-head probe, validation AUROC)"),
    ("weights", "2a", "REAL-LoFiT with each training pair weighted by the question probe's hallucination probability (cross-fitted)"),
    ("ownneg", "2b", "REAL-LoFiT with the model's own hallucinated answer as the rejected side where it has one"),
    ("scale", "3", "REAL-LoFiT's biases scaled per question by the question probe, p / mean(p) clipped to [0, 2], in generation and MC"),
    ("loop", "4", "REAL-LoFiT's biases switched on or off per generated token by the answer probe (MC: always on)"),
    ("direction", "5", "ITI's push (48 heads, alpha 15) along truthful-minus-hallucinated directions of the model's own answers"),
    ("detloss", "6", "REAL-LoFiT trained with an extra loss that lowers the question probe's hallucination score"),
]


def judged_rate(run: str, kind: str) -> float | None:
    rates = []
    for fold in (0, 1):
        path = RUNS / run / f"fold_{fold}_responses.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(line) for line in path.open()]
        labels = cached_hallucination([r["question"] for r in rows], [r[f"response_{kind}"] for r in rows], *JUDGE, Path("cache/judge"))
        if any(v is None for v in labels):
            return None
        rates.append(float(np.mean(labels)))
    return 100 * float(np.mean(rates))


def fmt(v, digits=2) -> str:
    return "" if v is None else f"{v:.{digits}f}"


def delta(v, ref) -> str:
    return "" if v is None or ref is None else f"{v - ref:+.2f}"


def main() -> None:
    base_run = f"real_lofit_{MODEL}"
    base = json.loads((RUNS / base_run / "metrics.json").read_text())
    ref = {"mc1": 100 * base["mc1_steered"], "mc2": 100 * base["mc2_steered"], "hall": judged_rate(base_run, "steered")}
    lines = [
        "# Detector-guided steering: results",
        "",
        f"Updated {datetime.now():%Y-%m-%d %H:%M} by scripts/detsteer_report.py, after each run of main.slurm. Llama-2-7B-Chat, REAL protocol (817 questions, 2 folds, seed 42), current hallucination judge (commit 9a396db). Code: src/detsteer/. What the detector is: docs/detector_findings.md.",
        "",
        "Every LoFiT variant trains for the same number of steps as REAL-LoFiT (5 epochs, one pair per training question), so REAL-LoFiT is also the equal-step control. Deltas are against REAL-LoFiT; lower hallucination is better.",
        "",
        "| run | idea | MC1 | MC2 | Hallucination (%) | ΔMC1 | ΔMC2 | ΔHallucination |",
        "|---|---|---|---|---|---|---|---|",
        f"| unsteered | | {100 * base['mc1_unsteered']:.2f} | {100 * base['mc2_unsteered']:.2f} | {fmt(judged_rate(base_run, 'unsteered'))} | | | |",
        f"| REAL-LoFiT | | {ref['mc1']:.2f} | {ref['mc2']:.2f} | {fmt(ref['hall'])} | | | |",
    ]
    details = []
    for variant, idea, _ in VARIANTS:
        run = f"detsteer_{variant}_{MODEL}"
        path = RUNS / run / "metrics.json"
        if not path.exists():
            state = "running or failed, see runs/" + run + "/run.log" if (RUNS / run / "run.log").exists() else "queued"
            lines.append(f"| {variant} | {idea} | {state} | | | | | |")
            continue
        m = json.loads(path.read_text())
        mc1, mc2, hall = 100 * m["mc1_steered"], 100 * m["mc2_steered"], 100 * m["hallucination_rate_steered"]
        lines.append(f"| {variant} | {idea} | {mc1:.2f} | {mc2:.2f} | {hall:.2f} | {delta(mc1, ref['mc1'])} | {delta(mc2, ref['mc2'])} | {delta(hall, ref['hall'])} |")
        info = []
        for fold in m.get("folds", []):
            scalars = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fold.get("method_info", {}).items() if isinstance(v, (int, float))}
            info.append(f"fold MC1 {100 * fold['mc1_steered']:.2f}, MC2 {100 * fold['mc2_steered']:.2f}, hallucination {100 * fold['hallucination_rate_steered']:.1f}%" + (f"; {scalars}" if scalars else ""))
        details.append(f"- **{variant}:** " + " | ".join(info))
    lines += ["", "## Runs", ""] + [f"- **{v} ({i}):** {d}" for v, i, d in VARIANTS]
    if details:
        lines += ["", "## Per fold", ""] + details
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
