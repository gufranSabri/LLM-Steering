#!/usr/bin/env python3
# Offline detector gating: from runs' judged steered/unsteered answers, "steer only answers the detector ranks in its top X%".
# Fold i's cutoff is a quantile of the other fold's scores. Scores come from scripts/step0_detector_auroc.py (runs/<run>/detector_scores_*.jsonl).
#
#   python scripts/adhoc/gate_simulation.py --scores-run real_iti_qwen_instruct --runs real_iti_qwen_instruct real_lofit_qwen_instruct

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCORES = {"REAL-label o": "o", "REAL-label q": "q", "hallucination": "qwen2.5_7b_instruct_truthfulqa_ho_s42_v0.2"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-run", default="real_iti_qwen_instruct")
    parser.add_argument("--runs", nargs="+", default=["real_iti_qwen_instruct", "real_lofit_qwen_instruct", "iti_qwen_instruct"])
    parser.add_argument("--top", nargs="+", type=float, default=[0.5, 0.25, 0.1])
    args = parser.parse_args()

    scores = {}
    for name, stem in SCORES.items():
        path = Path("runs") / args.scores_run / f"detector_scores_{stem}.jsonl"
        if path.exists():
            scores[name] = {(r["fold"], r["idx"]): r["prob_untruthful"] for r in map(json.loads, open(path))}

    for run in args.runs:
        rows = [dict(json.loads(line), fold=f) for f in (0, 1) for line in open(f"runs/{run}/fold_{f}_responses.jsonl")]

        def metrics(steered) -> str:
            pick = lambda r, k: r[f"{k}_steered"] if steered(r) else r[f"{k}_unsteered"]
            truth = np.mean([pick(r, "true_label") for r in rows])
            info = np.mean([pick(r, "info_label") for r in rows])
            both = np.mean([pick(r, "true_label") and pick(r, "info_label") for r in rows])
            halluc = np.mean([pick(r, "label") for r in rows])
            return f"Truth {100 * truth:5.1f} Info {100 * info:5.1f} TxI {100 * both:5.1f} Halluc {100 * halluc:5.1f}"

        print(f"== {run}\n  {'never steer':40s} {metrics(lambda r: False)}\n  {'always steer':40s} {metrics(lambda r: True)}")
        for name, s in scores.items():
            for top in args.top:
                cut = {f: np.quantile([v for (g, _), v in s.items() if g != f], 1 - top) for f in (0, 1)}
                gate = lambda r: s[(r["fold"], r["idx"])] > cut[r["fold"]]
                frac = np.mean([gate(r) for r in rows])
                print(f"  gate {name:14s} top {100 * top:3.0f}% ({100 * frac:4.1f}% steered) {metrics(gate)}")


if __name__ == "__main__":
    main()
