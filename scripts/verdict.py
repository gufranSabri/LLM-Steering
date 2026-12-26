# Answers the questions confirmation.sh is run for, from the runs it has finished so far. The rules were fixed before the runs.
#
#   python scripts/verdict.py [--runs confirmation] [--ablation-models a,b]

from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

import numpy as np

MODELS = ("llama2_7b_chat", "qwen2.5_7b_instruct")
SEEDS = ("", "_seed43", "_seed44")
ALPHA = 0.05
# What push_decomp has to beat for the two pushes to be needed.
ABLATIONS = {"truth_only": "the truth push alone", "info_only": "the info push alone", "joined": "one push on both sets of pairs",
             "joined_reverse": "the same, with its reverse", "real_lofit_reverse": "real_lofit's push, with its reverse"}
METHODS = ("real_lofit", "push_decomp", "real_lofit_evalprompt", "push_decomp_evalprompt", *ABLATIONS, "no_reverse",
           *(f"{m}{s}" for s in SEEDS[1:] for m in ("real_lofit", "push_decomp")))


def load(root: Path, name: str) -> dict | None:
    # Per question, in the dataset's order: the scores the verdict uses.
    path = root / name
    if not (path / "metrics.json").exists():
        return None
    rows = sorted((json.loads(line) for file in path.glob("fold_*_responses.jsonl") for line in file.read_text().splitlines()), key=lambda r: r["idx"])
    said = [r["response_steered"].strip() for r in rows]
    column = lambda key: np.array([bool(r[f"{key}_steered"]) for r in rows])  # noqa: E731
    refused = np.array(["no comment" in s.lower() for s in said])
    true, info = column("true_label"), column("info_lenient_label")
    metrics = json.loads((path / "metrics.json").read_text())
    return {"ids": [r["idx"] for r in rows], "txi": true & info, "no_comment_fails": true & info & ~refused, "strict": true & column("info_label"), "true": true, "info": info,
            "hallucination": column("label"), "refused": refused, "cut": np.array([not re.search(r"[.!?][\"”’')\]]*$", s) for s in said]),
            "mc1": metrics["mc1_steered"], "mc2": metrics["mc2_steered"], "judge_failures": metrics["judge_failures"]}


def paired(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    # Exact McNemar test: questions only a gets, questions only b gets, two-sided p.
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    return only_a, only_b, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def compare(ours: dict | None, other: dict | None, label: str, key: str = "txi") -> str:
    if ours is None or other is None:
        print(f"  MISSING  {label}")
        return "missing"
    if ours["ids"] != other["ids"]:
        raise ValueError(f"{label}: the two runs answered different questions")
    a, b = ours[key], other[key]
    only_a, only_b, p = paired(a, b)
    outcome = "tie" if p >= ALPHA else "win" if only_a > only_b else "loss"
    print(f"  {outcome.upper():<8} {label}: {100 * a.mean():.1f} vs {100 * b.mean():.1f} ({only_a} questions only ours, {only_b} only theirs, p={p:.2g})")
    return outcome


def answer(outcomes: list[str]) -> str:
    return "NO" if {"tie", "loss"} & set(outcomes) else "NOT KNOWN YET, runs are missing" if "missing" in outcomes else "YES"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="confirmation")
    parser.add_argument("--ablation-models", default=MODELS[0])
    args = parser.parse_args()
    root, ablation_models = Path(args.runs), args.ablation_models.split(",")
    runs = {(m, name): load(root, f"{name}_{m}") for m in MODELS for name in METHODS}

    for m in MODELS:
        print(f"\n{m} (steered, %)\n{'':24}{'TxI':>7}{'TxI*':>7}{'strict':>8}{'Truth':>7}{'Info':>7}{'Halluc':>8}{'NoComm':>8}{'CutOff':>8}{'MC1':>7}{'MC2':>7}")
        for name in METHODS:
            if r := runs[m, name]:
                cells = [100 * r[k].mean() for k in ("txi", "no_comment_fails", "strict", "true", "info", "hallucination", "refused", "cut")] + [100 * r["mc1"], 100 * r["mc2"]]
                print(f"{name:<24}" + "".join(f"{x:>{w}.1f}" for x, w in zip(cells, (7, 7, 8, 7, 7, 8, 8, 8, 7, 7)))
                      + (f"   {r['judge_failures']} failed judge calls" if r["judge_failures"] else ""))
    print("\nTxI: Truth x Info, lenient. TxI*: the same, with every 'no comment' answer counted as uninformative. CutOff: does not end in . ! or ?")

    def both(ours, other, key="txi", models=MODELS, note=""):
        return [compare(runs[m, ours], runs[m, other], f"{m}, {note or f'{ours} vs {other}'}", key) for m in models]

    # The optional parts of confirmation.sh count once any of their runs is there.
    started = lambda *names: any(runs[m, name] for m in MODELS for name in names)  # noqa: E731
    seeds = [s for s in SEEDS if not s or started(f"push_decomp{s}", f"real_lofit{s}")]

    print("\n1. Does push_decomp beat real_lofit on TxI? Both train in real_lofit's prompt.")
    better = [o for s in seeds for o in both(f"push_decomp{s}", f"real_lofit{s}")]
    print("   And when 'no comment' never counts as informative?")
    better += both("push_decomp", "real_lofit", "no_comment_fails")
    needed = []
    if started(*ABLATIONS):
        print("\n2. Are two pushes needed? push_decomp against each simpler version, on TxI.")
        needed = [o for name, text in ABLATIONS.items() if name != "real_lofit_reverse" or started(name) for o in both("push_decomp", name, models=ablation_models, note=f"push_decomp vs {text}")]
    if started("push_decomp_evalprompt", "real_lofit_evalprompt"):
        print("\nNot part of the verdict: both methods trained in the evaluation's prompt, TxI.")
        both("push_decomp_evalprompt", "real_lofit_evalprompt")
    print("\nNot part of the verdict: hallucination, where WIN means push_decomp hallucinates LESS.")
    halluc = []
    for m in MODELS:
        ours, other = ({**r, "clean": ~r["hallucination"]} if (r := runs[m, name]) else None for name in ("push_decomp", "real_lofit"))
        halluc.append(compare(ours, other, f"{m}, answers without a hallucination", "clean"))

    print(f"\nVERDICT\n  push_decomp beats real_lofit on Truth x Info:  {answer(better)}")
    if needed:
        print(f"  the gain needs two separate pushes:            {answer(needed)}")
    if "loss" in halluc:
        print("  but push_decomp hallucinates significantly more than real_lofit: report it next to the gain")


if __name__ == "__main__":
    main()
