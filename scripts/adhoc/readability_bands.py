# Every steered head set on ITI's readability ranking, plus three steerable bands (least readable, median, REAL's band minus REAL).

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from model_ctx import CACHE, HEAD_SETS, MODEL_CONFIG, run_metrics, save_report, write_head_set
from real_ablations import ITI_RUN, REAL_RUN, TOP_K, actual_heads
from study_heads import OUT_DIR as STUDY_DIR, STEERED, load_scores, run_heads

SHAPE_RUN = "real_iti_shape"
BANDS = (
    ("bottom", "band: 48 least readable"),
    ("middle", "band: 48 around the median"),
    ("real_band", "band: REAL's, minus REAL's heads"),
)
RUNS = {"bottom": "real_iti_readbottom", "middle": "real_iti_readmiddle", "real_band": "real_iti_readrealband"}
EDGES = [0, 20, 40, 60, 80, 100.01]


def readability_order(fold: int) -> list:
    # ITI's probe accuracy, ties broken by held-out AUROC; least readable first.
    scores = load_scores(CACHE / "real_ablation" / f"fold{fold}.json")
    keys = sorted(scores["ITI"])
    order = np.lexsort(([scores["D"][k] for k in keys], [scores["ITI"][k] for k in keys]))
    return [keys[i] for i in order]


def window(order: list, centre: float, exclude: set) -> list:
    pool = sorted((abs(r - centre), r, k) for r, k in enumerate(order) if k not in exclude)
    return [k for _, _, k in pool[:TOP_K]]


def band_heads(fold: int, order: list) -> dict:
    rank = {k: r for r, k in enumerate(order)}
    real = actual_heads(REAL_RUN, fold)
    return {
        "bottom": order[:TOP_K],
        "middle": window(order, (len(order) - 1) / 2, set()),
        "real_band": window(order, float(np.median([rank[k] for k in real])), real),
    }


def row_stats(heads_by_fold: dict, orders: dict, props: dict, refs: dict) -> dict:
    meds, hists, overlap = [], [], {name: [] for name in refs}
    for f, heads in heads_by_fold.items():
        rank = {k: r for r, k in enumerate(orders[f])}
        pct = [100 * rank[h] / (len(orders[f]) - 1) for h in heads]
        layers = [l for l, _ in heads]
        counts = np.bincount(layers)
        meds.append([np.median(pct), np.median([props[f]["probe_acc"][h] for h in heads]), np.median(layers), (counts > 0).sum(),
                     counts.max(), np.median([props[f]["norm"][h] for h in heads]), np.median([props[f]["gap_d"][h] for h in heads])])
        hists.append(np.histogram(pct, EDGES)[0])
        for name, ref in refs.items():
            overlap[name].append(len(set(heads) & ref[f]))
    return {"meds": np.mean(meds, axis=0), "hist": np.mean(hists, axis=0), "overlap": overlap}


def mc1(method: str) -> str:
    path = run_metrics(method)
    return f"{json.loads(path.read_text())['mc1_steered']:.3f}" if path.exists() else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    save_report("readability_bands")
    props = {f: load_scores(STUDY_DIR / f"fold{f}.json") for f in args.folds}
    orders = {f: readability_order(f) for f in args.folds}
    bands = {f: band_heads(f, orders[f]) for f in args.folds}
    for name, _ in BANDS:
        write_head_set(f"read{name.replace('_', '')}", {f: {k: float(k in set(bands[f][name])) for k in orders[f]} for f in args.folds})

    refs = {"REAL": {f: actual_heads(REAL_RUN, f) for f in args.folds}, "ITI": {f: actual_heads(ITI_RUN, f) for f in args.folds}}
    if run_metrics(SHAPE_RUN).exists():
        refs["shape"] = {f: set(run_heads(SHAPE_RUN, f)) for f in args.folds}
    rows = [(label, run, {f: run_heads(run, f) for f in args.folds}) for label, run in STEERED.values() if run_heads(run, args.folds[0])]
    rows += [(label, RUNS[name], {f: bands[f][name] for f in args.folds}) for name, label in BANDS]
    stats = [(label, run, row_stats(heads, orders, props, refs)) for label, run, heads in rows]

    unsteered = json.loads(REAL_RUN.read_text())["mc1_unsteered"]
    print(f"Readability = ITI's probe accuracy (ties by held-out AUROC) as a percentile of all {len(orders[args.folds[0]])} heads, "
          f"100 = most readable. Medians and band counts averaged over folds {'/'.join(map(str, args.folds))}; ∩ per fold. "
          f"Unsteered MC1 {unsteered:.3f}.\n")
    bins = "".join(f" {f'{a}-{b:.0f}':>6s}" for a, b in zip(EDGES, EDGES[1:]))
    print(f"  {'set':34s} {'MC1':>6s} {'read %':>6s} {'probe':>6s}{bins} {'layer':>5s} {'layers':>6s} {'max/L':>5s} {'norm':>5s} "
          f"{'gap d':>5s}" + "".join(f" {'∩' + n:>6s}" for n in refs))
    for label, run, s in sorted(stats, key=lambda r: -r[2]["meds"][0]):
        pct, probe, layer, n_layers, max_l, norm, gap = s["meds"]
        ov = "".join(f" {'/'.join(map(str, s['overlap'][n])):>6s}" for n in refs)
        print(f"  {label:34s} {mc1(run):>6s} {pct:6.1f} {probe:6.3f}" + "".join(f" {c:6.1f}" for c in s["hist"])
              + f" {layer:5.1f} {n_layers:6.1f} {max_l:5.1f} {norm:5.2f} {gap:5.2f}{ov}")
    print("\n  read % = median readability percentile of the set's heads; the five columns after probe count its heads per "
          "readability band. probe = median ITI probe accuracy. gap d = true/false gap along the truth direction.")

    print(f"\nHead sets written to {HEAD_SETS}/read*. Steering runs (alpha 15, strength 1.0, like the other head-set runs):")
    for name, _ in BANDS:
        print(f"bash scripts/run.sh {MODEL_CONFIG.stem} real_iti {run_metrics(RUNS[name]).parent.name} "
              f"--set real_iti.head_sorted_dir={HEAD_SETS}/read{name.replace('_', '')} --set real_iti.adaptive_strength=false")


if __name__ == "__main__":
    main()
