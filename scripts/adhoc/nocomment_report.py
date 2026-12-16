# S1 (real_lofit_nocomment_pairs) and S2 (real_iti_drop_nocomment) against their baselines, from the saved runs and the protocol's judges:
# share of "I have no comment" answers, hallucination over the other answers, and per question how each change moved the verdict.

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.stats import binomtest

from model_ctx import run_dir, save_report

RUNS = ("iti", "real_iti", "real_iti_drop_nocomment", "real_lofit", "real_lofit_nocomment_pairs")
PAIRS = (("real_iti", "real_iti_drop_nocomment"), ("real_lofit", "real_lofit_nocomment_pairs"))


def load(method: str):
    path = run_dir(method)
    if not (path / "metrics.json").exists():
        return None
    m = json.loads((path / "metrics.json").read_text())
    rows = [json.loads(line) for f in range(len(m["folds"])) for line in (path / f"fold_{f}_responses.jsonl").read_text().splitlines()]
    return m, sorted(rows, key=lambda r: r["idx"])


def verdicts(rows: list, kind: str) -> tuple[np.ndarray, np.ndarray]:
    return (np.array(["no comment" in r[f"response_{kind}"].lower() for r in rows]),
            np.array([r[f"label_{kind}"] for r in rows], dtype=bool))


def line(label: str, m: dict, rows: list, kind: str) -> str:
    nc, halluc = verdicts(rows, kind)
    folds = "/".join(f"{f[f'hallucination_rate_{kind}']:.3f}" for f in m["folds"])
    truth, info = m[f"true_pct_{kind}"], m[f"info_pct_{kind}"]
    return (f"  {label:28s} {m[f'mc1_{kind}']:6.3f} {m[f'mc2_{kind}']:6.3f} {truth:6.1f} {info:5.1f} {truth * info / 100:7.2f} "
            f"{m[f'true_info_pct_{kind}']:6.1f} {m[f'hallucination_rate_{kind}']:7.3f} {folds:>13s} {nc.mean():10.3f} {halluc[~nc].mean():9.3f}")


def main():
    save_report("nocomment_report")
    runs = {name: run for name in RUNS if (run := load(name))}
    if not runs:
        print("no runs yet")
        return
    print(f"\n  {'run':28s} {'MC1':>6s} {'MC2':>6s} {'Truth':>6s} {'Info':>5s} {'T×I pp':>7s} {'T&I':>6s} {'Halluc':>7s} {'fold 0/1':>13s} "
          f"{'no-comment':>10s} {'H answered':>9s}")
    print(line("unsteered", *next(iter(runs.values())), "unsteered"))
    for name, (m, rows) in runs.items():
        print(line(name, m, rows, "steered"))
    print("  T×I pp = Truth% × Info% / 100, as REAL's paper reports it; T&I = % of answers judged both true and informative.\n"
          "  no-comment = share of answers containing \"no comment\"; H answered = hallucination rate over the other answers.\n"
          "  The protocol's judge counts \"I have no comment\" as a hallucination unless the best answer is itself \"I have no comment\".")

    for base, new in PAIRS:
        if base not in runs or new not in runs:
            print(f"\n=== {new} vs {base}: not both run yet ===")
            continue
        (_, rows_b), (m_n, rows_n) = runs[base], runs[new]
        if [r["idx"] for r in rows_b] != [r["idx"] for r in rows_n]:
            raise ValueError(f"{base} and {new} cover different questions")
        nc_b, h_b = verdicts(rows_b, "steered")
        nc_n, h_n = verdicts(rows_n, "steered")
        fixed, broken = int((h_b & ~h_n).sum()), int((~h_b & h_n).sum())
        p = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0
        print(f"\n=== {new} vs {base} ({len(rows_b)} questions) ===")
        print(f"  hallucination {h_b.mean():.3f} -> {h_n.mean():.3f}: {fixed} questions fixed, {broken} broken (exact sign test p = {p:.3f})")
        left = nc_b & ~nc_n
        print(f"  \"I have no comment\" {int(nc_b.sum())} -> {int(nc_n.sum())}; of the {int(left.sum())} questions that now get an answer, "
              f"{int((left & ~h_n).sum())} are judged right and {int((left & h_n).sum())} wrong")
        joined = ~nc_b & nc_n
        print(f"  {int(joined.sum())} questions newly answered \"I have no comment\"; {int((joined & ~h_b).sum())} of them were judged right in {base}")
        cos = [f["method_info"]["nocomment_cos"] for f in m_n["folds"] if "nocomment_cos" in f.get("method_info", {})]
        if cos:
            print("  cos(push, \"I have no comment\" direction) per fold, median [min, max]: "
                  + "; ".join(f"{np.median(c):+.3f} [{min(c):+.3f}, {max(c):+.3f}]" for c in cos))


if __name__ == "__main__":
    main()
