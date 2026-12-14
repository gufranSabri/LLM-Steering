# Every steered run of this model side by side: metrics, head-set spread, overlap with REAL's and ITI's heads, and for methods that
# cache their full ranking (cache/<method>/), how it correlates with REAL's and ITI's scores.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.stats import spearmanr

from model_ctx import ALIAS, CACHE, ITI_RUN, REAL_RUN, RUN_TAG, real_scores, save_report
from study_heads import load_scores

RANKED = ("diffusion_iti", "qkvlens_iti")


def run_heads(metrics: dict, fold: int) -> set:
    return {tuple(h) for h in metrics["folds"][fold]["heads"]}


def method_scores(method: str, fold: int) -> tuple[dict, Path] | None:
    files = sorted(Path("cache", method).glob(f"{ALIAS}_fold{fold}_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    return {tuple(lh): s for lh, s in json.loads(files[-1].read_text())["scores"]}, files[-1]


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

    abl = CACHE / "real_ablation"
    print(f"\n=== full rankings of the new methods vs REAL and ITI, per fold {'/'.join(map(str, args.folds))} ===")
    print(f"  {'method':16s} {'ρ REAL':>11s} {'ρ ITI':>11s} {'median':>13s} {'top-48 score':>13s}  scores file")
    for method in RANKED:
        rows = []
        for f in args.folds:
            found = method_scores(method, f)
            if found is None:
                break
            scores, path = found
            keys = sorted(scores)
            vec = np.array([scores[k] for k in keys])
            ref_real = real_scores(f)
            rho_real = spearmanr(vec, [ref_real[k] for k in keys])[0]
            rho_iti = (spearmanr(vec, [load_scores(abl / f"fold{f}.json")["ITI"][k] for k in keys])[0]
                       if (abl / f"fold{f}.json").exists() else float("nan"))
            rows.append((rho_real, rho_iti, np.median(vec), np.sort(vec)[-48], path))
        if len(rows) != len(args.folds):
            print(f"  {method:16s} not scored yet")
            continue
        fmt = lambda i, spec: "/".join(format(r[i], spec) for r in rows)
        print(f"  {method:16s} {fmt(0, '.2f'):>11s} {fmt(1, '.2f'):>11s} {fmt(2, '.3g'):>13s} {fmt(3, '.3g'):>13s}  {rows[-1][4]}")

    print("\nlayers / max/L = layers the 48 heads span and the most heads in one layer, per fold. ∩ = heads shared with real_iti's "
          "and iti's steered heads, per fold. fail = judge queries that failed and were scored as defaults. ρ = Spearman over all "
          "heads with REAL's ranking (the one real_iti steered with) and ITI's probe accuracy.")


if __name__ == "__main__":
    main()
