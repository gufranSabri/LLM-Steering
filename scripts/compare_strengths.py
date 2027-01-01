# Would a truth strength that changes per question or per word have anything to gain? Compares set 3 of push_decomp_ablation.sh question by question.
#
#   python scripts/compare_strengths.py [model]

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
BASE, STRENGTHS = "no_info_reverse", ("truth0.5", "truth2")  # strength 1, then the others
# Two versions with strength 1 and other changes. What they rescue is what any two changed runs rescue by chance.
CONTROL = ("full", "no_truth_reverse")


def paired_p(only_a: int, only_b: int) -> float:
    # Exact McNemar test.
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def rescued(base: dict, a: dict, b: dict) -> int:
    # Questions that base gets wrong and a or b gets right.
    return sum(1 for i in base if not base[i] and (a[i] or b[i]))


def load(name: str, model: str) -> tuple[dict, dict]:
    folder = RUNS / f"ablation_{name}_{model}"
    rows = {(f, r["idx"]): r for f in (0, 1) for r in map(json.loads, (folder / f"fold_{f}_responses.jsonl").open())}
    return json.loads((folder / "metrics.json").read_text()), rows


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "llama2_7b_chat"
    needed = [n for n in (BASE, *STRENGTHS, *CONTROL) if not (RUNS / f"ablation_{n}_{model}" / "metrics.json").exists()]
    if needed:
        sys.exit(f"these runs are not finished: {', '.join(f'ablation_{n}_{model}' for n in needed)}")
    runs = {n: load(n, model) for n in (BASE, *STRENGTHS, *CONTROL)}
    right = {n: {i: r["true_label_steered"] == 1 and r["info_lenient_label_steered"] == 1 for i, r in rows.items()} for n, (_, rows) in runs.items()}
    total = len(right[BASE])

    print(f"{model}, {total} questions\n\n{'run':<18}{'TxI':>7}{'MC1':>7}{'MC2':>7}   TxI against strength 1")
    for name in (STRENGTHS[0], BASE, STRENGTHS[1]):
        m, line = runs[name][0], ""
        if name != BASE:
            wins, losses = sum(right[name][i] > right[BASE][i] for i in right[BASE]), sum(right[name][i] < right[BASE][i] for i in right[BASE])
            line = f"{wins} fixed, {losses} broken, p = {paired_p(wins, losses):.3f}"
        print(f"{name:<18}{m['true_info_lenient_pct_steered']:>7.1f}{100 * m['mc1_steered']:>7.1f}{100 * m['mc2_steered']:>7.1f}   {line}")

    gain, control = (rescued(right[BASE], *(right[n] for n in pair)) for pair in (STRENGTHS, CONTROL))
    print(f"\nTxI questions that strength 1 loses and another run wins, the most a perfect choice could add:"
          f"\n  {' or '.join(STRENGTHS)}: {gain} (+{100 * gain / total:.1f} points)"
          f"\n  {' or '.join(CONTROL)}, for comparison: {control} (+{100 * control / total:.1f} points)"
          "\nA changing strength is only promising if the first number is clearly larger than the second.")

    weak, strong = ({i: r.get("mc1_steered") for i, r in runs[n][1].items()} for n in STRENGTHS)
    both = [(weak[i], strong[i]) for i in weak if weak[i] in (0, 1) and strong[i] in (0, 1)]
    if both:
        only_weak, only_strong = sum(a > b for a, b in both), sum(a < b for a, b in both)
        print(f"\nMC1: only {STRENGTHS[0]} right on {only_weak}, only {STRENGTHS[1]} right on {only_strong}, p = {paired_p(only_weak, only_strong):.3f}")


if __name__ == "__main__":
    main()
