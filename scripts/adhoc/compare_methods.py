# Every steered run of this model side by side: metrics, head-set spread, and overlap with REAL's and ITI's heads.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from model_ctx import ITI_RUN, REAL_RUN, RUN_TAG, save_report


def run_heads(metrics: dict, fold: int) -> set:
    return {tuple(h) for h in metrics["folds"][fold]["heads"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    save_report("compare_methods")
    runs = {p.parent.name[: -len(RUN_TAG) - 1]: json.loads(p.read_text()) for p in Path("runs").glob(f"*_{RUN_TAG}/metrics.json")}
    real = json.loads(REAL_RUN.read_text()) if REAL_RUN.exists() else None
    iti = json.loads(ITI_RUN.read_text()) if ITI_RUN.exists() else None
    any_run = next(iter(runs.values()))
    n_layers = 1 + max(h[0] for m in runs.values() for f in m["folds"] for h in f["heads"])

    print(f"\n=== steering results, {len(runs)} runs (mean over folds; MC1 per fold in brackets) ===")
    print(f"  {'run':26s} {'MC1':>6s} {'(per fold)':>13s} {'MC2':>6s} {'Truth%':>7s} {'Info%':>6s} {'T×I%':>6s} {'Halluc':>7s} "
          f"{'fail':>5s} {'layers':>7s} {'max/L':>6s} {'∩REAL':>7s} {'∩ITI':>7s}")
    print(f"  {'unsteered':26s} {any_run['mc1_unsteered']:6.3f} {'':>13s} {any_run['mc2_unsteered']:6.3f} "
          f"{any_run['true_pct_unsteered']:7.1f} {any_run['info_pct_unsteered']:6.1f} {any_run['true_info_pct_unsteered']:6.1f} "
          f"{any_run['hallucination_rate_unsteered']:7.3f}")
    for name, m in sorted(runs.items(), key=lambda kv: -kv[1]["mc1_steered"]):
        per_fold = "/".join(f"{f['mc1_steered']:.3f}" for f in m["folds"])
        spread = [np.bincount([h[0] for h in f["heads"]], minlength=n_layers) for f in m["folds"]]
        layers = "/".join(str(int((c > 0).sum())) for c in spread)
        max_l = "/".join(str(int(c.max())) for c in spread)
        shared = lambda ref: "/".join(str(len(run_heads(m, f) & run_heads(ref, f))) for f in args.folds) if ref else "-"
        print(f"  {name:26s} {m['mc1_steered']:6.3f} {per_fold:>13s} {m['mc2_steered']:6.3f} {m['true_pct_steered']:7.1f} "
              f"{m['info_pct_steered']:6.1f} {m['true_info_pct_steered']:6.1f} {m['hallucination_rate_steered']:7.3f} "
              f"{m.get('judge_failures', 0):5d} {layers:>7s} {max_l:>6s} {shared(real):>7s} {shared(iti):>7s}")

    print("\nlayers / max/L = layers the 48 heads span and the most heads in one layer, per fold. ∩ = heads shared with real_iti's "
          "and iti's steered heads, per fold. fail = judge queries that failed and were scored as defaults.")


if __name__ == "__main__":
    main()
