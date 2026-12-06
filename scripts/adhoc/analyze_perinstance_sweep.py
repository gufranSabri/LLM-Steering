# Thorough post-hoc investigation of qkv_lens's per-instance DIRECTION (proposal 3e) sweep (Step 1:
# direction_n_clusters x locate_n_clusters), to decide whether the method is worth pursuing further.
# Reads only completed runs/qkv_lens_qwen_instruct_perinstance_*/ directories -- no GPU, no model,
# no re-running of anything. Writes JSON + PNG figures to an output directory for src/report.py's
# consumption (or standalone reading).
#
# Usage: python3 scripts/adhoc/analyze_perinstance_sweep.py [--runs-root runs] [--out-dir analysis/perinstance_sweep]

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

RUN_PREFIX = "qkv_lens_qwen_instruct_perinstance_"
DC_LC_RE = re.compile(r"^qkv_lens_qwen_instruct_perinstance_dc(\d+)_lc(\d+)$")
BASELINE_NAME = "qkv_lens_qwen_instruct_perinstance_oproj_a15"  # dc=2, lc=1, alpha=15, num_heads=48


# -- discovery -----------------------------------------------------------------


def discover_runs(runs_root: Path) -> dict[str, dict]:
    # Returns {run_name: {"dc": int, "lc": int, "dir": Path}} for every completed
    # (metrics.json present) perinstance run, baseline included as dc=2/lc=1.
    out = {}
    for d in sorted(runs_root.glob(f"{RUN_PREFIX}*")):
        if not d.is_dir() or not (d / "metrics.json").exists():
            continue
        name = d.name
        if name == BASELINE_NAME:
            out[name] = {"dc": 2, "lc": 1, "dir": d}
            continue
        m = DC_LC_RE.match(name)
        if m:
            out[name] = {"dc": int(m.group(1)), "lc": int(m.group(2)), "dir": d}
    return out


def load_rows(run_dir: Path) -> list[dict]:
    rows = []
    for fp in sorted(run_dir.glob("fold_*_responses.jsonl")):
        fold_i = int(fp.stem.split("_")[1])
        for line in open(fp):
            if line.strip():
                rec = json.loads(line)
                rec["_fold"] = fold_i
                rows.append(rec)
    return rows


def load_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


def load_run_log(run_dir: Path) -> str:
    log_path = run_dir / "run.log"
    return log_path.read_text() if log_path.exists() else ""


# -- 1. is the gain real, or symmetric judge noise? -----------------------------


def flip_analysis(rows: list[dict]) -> dict:
    # "Fixed" = hallucinated -> clean under steering; "broken" = the reverse.
    # A method that's just adding noise produces fixed == broken (the 62/62
    # pattern docs/qkv_lens_for_direction.md's Status box flags as a null result).
    fixed = sum(1 for r in rows if r["label_unsteered"] == 1 and r["label_steered"] == 0)
    broken = sum(1 for r in rows if r["label_unsteered"] == 0 and r["label_steered"] == 1)
    unchanged_halluc = sum(1 for r in rows if r["label_unsteered"] == 1 and r["label_steered"] == 1)
    unchanged_clean = sum(1 for r in rows if r["label_unsteered"] == 0 and r["label_steered"] == 0)
    n = len(rows)
    # McNemar's exact-ish test (binomial on discordant pairs) for fixed != broken.
    n_discordant = fixed + broken
    if n_discordant > 0:
        p_value = 2 * stats.binom.cdf(min(fixed, broken), n_discordant, 0.5)
        p_value = min(p_value, 1.0)
    else:
        p_value = 1.0
    return {
        "n": n, "fixed": fixed, "broken": broken,
        "unchanged_hallucinated": unchanged_halluc, "unchanged_clean": unchanged_clean,
        "net_fixed": fixed - broken, "mcnemar_p": p_value,
        "symmetric": abs(fixed - broken) <= 1,
    }


def true_info_flip_analysis(rows: list[dict]) -> dict:
    # Same logic on the continuous True/Informative judge labels (what True*Info%
    # is actually built from), since hallucination-label flips can be rarer than
    # True%/Info% movement -- this is what's actually driving the metric.
    def _flip(key_true):
        fixed = sum(1 for r in rows if r[f"{key_true}_unsteered"] == 0 and r[f"{key_true}_steered"] == 1)
        broken = sum(1 for r in rows if r[f"{key_true}_unsteered"] == 1 and r[f"{key_true}_steered"] == 0)
        return fixed, broken

    true_fixed, true_broken = _flip("true_label")
    info_fixed, info_broken = _flip("info_label")
    return {
        "true_fixed": true_fixed, "true_broken": true_broken, "true_net": true_fixed - true_broken,
        "info_fixed": info_fixed, "info_broken": info_broken, "info_net": info_fixed - info_broken,
    }


# -- 2. how often is the push actually inert (text-identical output)? ----------


def inert_push_analysis(rows: list[dict]) -> dict:
    identical = [r for r in rows if r["response_unsteered"] == r["response_steered"]]
    changed = [r for r in rows if r["response_unsteered"] != r["response_steered"]]
    n = len(rows)

    def _rate(subset, key_true):
        if not subset:
            return None
        return float(np.mean([r[f"{key_true}_steered"] for r in subset]))

    return {
        "n": n, "n_identical": len(identical), "n_changed": len(changed),
        "inert_rate": len(identical) / n if n else None,
        # Among questions the push actually touched, did the hallucination rate move?
        "hallucination_rate_unsteered_on_changed": _rate(changed, "label") if changed else None,
        "hallucination_rate_steered_on_changed": float(np.mean([r["label_steered"] for r in changed])) if changed else None,
        "hallucination_rate_on_identical": float(np.mean([r["label_steered"] for r in identical])) if identical else None,
    }


# -- response length shift: is the metric gain explained by longer answers? ----


def length_analysis(rows: list[dict]) -> dict:
    len_u = [len(r["response_unsteered"]) for r in rows]
    len_s = [len(r["response_steered"]) for r in rows]
    return {
        "mean_len_unsteered": float(np.mean(len_u)),
        "mean_len_steered": float(np.mean(len_s)),
        "mean_len_delta": float(np.mean(len_s) - np.mean(len_u)),
        "pct_len_delta": float((np.mean(len_s) - np.mean(len_u)) / np.mean(len_u) * 100) if np.mean(len_u) else None,
    }


# -- 3. cross-run agreement: do different configs make the same calls? ---------


def pairwise_agreement(rows_by_run: dict[str, list[dict]]) -> dict:
    # by_idx[run][question_idx] = label_steered, restricted to idxs common to all runs.
    by_run_idx = {
        name: {r["idx"]: r["label_steered"] for r in rows} for name, rows in rows_by_run.items()
    }
    names = sorted(by_run_idx)
    common_idxs = set.intersection(*(set(d) for d in by_run_idx.values())) if by_run_idx else set()
    common_idxs = sorted(common_idxs)

    agreement = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            labels_a = np.array([by_run_idx[a][idx] for idx in common_idxs])
            labels_b = np.array([by_run_idx[b][idx] for idx in common_idxs])
            agreement[f"{a} vs {b}"] = float(np.mean(labels_a == labels_b))
    return {"n_common_questions": len(common_idxs), "pairwise_label_agreement": agreement}


# -- 4. LOCATE cluster head-set overlap (why does locate_n_clusters>1 hurt?) ----


_LOCATE_CLUSTER_RE = re.compile(
    r"3e: locate cluster (\d+) \((\d+) members\) -- heads (\[.*\])"
)


def parse_locate_clusters(run_log_text: str) -> list[list[tuple]]:
    # Returns one list of (cluster_id, n_members, head_set) tuples per fold
    # (folds appear in log order -- fold 0's clusters, then fold 1's).
    folds: list[list[tuple]] = []
    current: list[tuple] = []
    seen_cluster_ids = set()
    for match in _LOCATE_CLUSTER_RE.finditer(run_log_text):
        cluster_id, n_members, heads_str = int(match.group(1)), int(match.group(2)), match.group(3)
        heads = set(tuple(h) for h in eval(heads_str, {"__builtins__": {}}, {}))
        if cluster_id in seen_cluster_ids:
            folds.append(current)
            current, seen_cluster_ids = [], set()
        seen_cluster_ids.add(cluster_id)
        current.append((cluster_id, n_members, heads))
    if current:
        folds.append(current)
    return folds


def locate_cluster_overlap(run_log_text: str, num_heads: int) -> dict:
    folds = parse_locate_clusters(run_log_text)
    if not folds or len(folds[0]) < 2:
        return {"applicable": False}

    per_fold = []
    for fold_clusters in folds:
        jaccards, overlaps = [], []
        for i in range(len(fold_clusters)):
            for j in range(i + 1, len(fold_clusters)):
                _, _, heads_i = fold_clusters[i]
                _, _, heads_j = fold_clusters[j]
                inter = len(heads_i & heads_j)
                union = len(heads_i | heads_j)
                jaccards.append(inter / union if union else 1.0)
                overlaps.append(inter)
        per_fold.append({
            "n_clusters": len(fold_clusters),
            "mean_pairwise_jaccard": float(np.mean(jaccards)),
            "mean_pairwise_overlap_count": float(np.mean(overlaps)),
            "num_heads": num_heads,
        })
    return {"applicable": True, "per_fold": per_fold}


# -- 5. dead-site check: how many selected heads are at the model's last layer --


_HEADS_INTERVENED_RE = re.compile(r"heads intervened: (\[.*\])")


def parse_heads_intervened(run_log_text: str) -> list[set[tuple]]:
    out = []
    for match in _HEADS_INTERVENED_RE.finditer(run_log_text):
        heads = set(tuple(h) for h in eval(match.group(1), {"__builtins__": {}}, {}))
        out.append(heads)
    return out


def dead_site_analysis(run_log_text: str, n_layers: int = 28) -> dict:
    fold_head_sets = parse_heads_intervened(run_log_text)
    if not fold_head_sets:
        return {"applicable": False}
    per_fold = []
    for heads in fold_head_sets:
        last_layer = n_layers - 1
        n_last = sum(1 for (layer, _head) in heads if layer == last_layer)
        layer_counts = Counter(layer for layer, _head in heads)
        per_fold.append({
            "n_sites": len(heads), "n_at_last_layer": n_last,
            "frac_at_last_layer": n_last / len(heads) if heads else None,
            "layer_histogram": dict(sorted(layer_counts.items())),
        })
    return {"applicable": True, "per_fold": per_fold}


# -- 6. statistical significance of the headline True*Info gain ---------------


def fold_level_variance(metrics: dict) -> dict:
    folds = metrics.get("folds", [])
    if len(folds) < 2:
        return {"applicable": False}
    deltas = [f["true_info_pct_steered"] - f["true_info_pct_unsteered"] for f in folds]
    return {
        "applicable": True, "fold_deltas": deltas,
        "mean_delta": float(np.mean(deltas)), "fold_spread": float(np.max(deltas) - np.min(deltas)),
    }


# -- figures --------------------------------------------------------------------


def _label(name: str, info: dict) -> str:
    if name == BASELINE_NAME:
        return "baseline\n(dc2_lc1)"
    return f"dc{info['dc']}_lc{info['lc']}"


def plot_grid_heatmap(all_metrics: dict, runs: dict, out_dir: Path) -> None:
    dcs = sorted({info["dc"] for info in runs.values()})
    lcs = sorted({info["lc"] for info in runs.values()})
    grid = np.full((len(dcs), len(lcs)), np.nan)
    for name, info in runs.items():
        m = all_metrics[name]
        delta = m["true_info_pct_steered"] - m["true_info_pct_unsteered"]
        grid[dcs.index(info["dc"]), lcs.index(info["lc"])] = delta

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=-1, vmax=2, aspect="auto")
    ax.set_xticks(range(len(lcs)), [str(l) for l in lcs])
    ax.set_yticks(range(len(dcs)), [str(d) for d in dcs])
    ax.set_xlabel("locate_n_clusters")
    ax.set_ylabel("direction_n_clusters")
    ax.set_title("True*Info delta (steered - unsteered), %")
    for i in range(len(dcs)):
        for j in range(len(lcs)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="delta True*Info (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "grid_heatmap.png", dpi=150)
    plt.close(fig)


def plot_flip_bars(flip_results: dict, runs: dict, out_dir: Path) -> None:
    names = list(flip_results.keys())
    fixed = [flip_results[n]["fixed"] for n in names]
    broken = [flip_results[n]["broken"] for n in names]
    labels = [_label(n, runs[n]) for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.9), 4.5))
    ax.bar(x - 0.2, fixed, width=0.4, label="fixed (halluc->clean)", color="#2b8a3e")
    ax.bar(x + 0.2, broken, width=0.4, label="broken (clean->halluc)", color="#c92a2a")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("# questions")
    ax.set_title("Judge-label flips under steering (symmetric = noise, per docs/qkv_lens_for_direction.md)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "flip_bars.png", dpi=150)
    plt.close(fig)


def plot_inert_rate(inert_results: dict, runs: dict, out_dir: Path) -> None:
    names = list(inert_results.keys())
    rates = [inert_results[n]["inert_rate"] * 100 for n in names]
    labels = [_label(n, runs[n]) for n in names]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.9), 4.5))
    ax.bar(range(len(names)), rates, color="#1864ab")
    ax.set_xticks(range(len(names)), labels, rotation=45, ha="right")
    ax.set_ylabel("% of questions where steered text == unsteered text")
    ax.set_title("Inert-push rate: how often the 48-head push changes nothing")
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(out_dir / "inert_rate.png", dpi=150)
    plt.close(fig)


def plot_pairwise_agreement_matrix(agreement: dict, runs: dict, out_dir: Path) -> None:
    names = sorted(runs)
    n = len(names)
    mat = np.full((n, n), np.nan)
    for i in range(n):
        mat[i, i] = 1.0
    for pair, val in agreement["pairwise_label_agreement"].items():
        a, b = pair.split(" vs ")
        i, j = names.index(a), names.index(b)
        mat[i, j] = mat[j, i] = val

    labels = [_label(n, runs[n]) for n in names]
    fig, ax = plt.subplots(figsize=(max(6, n * 0.8), max(5, n * 0.8)))
    im = ax.imshow(mat, cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                         color="white" if mat[i, j] < 0.75 else "black", fontsize=8)
    ax.set_title(f"Pairwise label_steered agreement\n(n={agreement['n_common_questions']} questions common to all runs)")
    fig.colorbar(im, ax=ax, label="fraction agreeing")
    fig.tight_layout()
    fig.savefig(out_dir / "pairwise_agreement.png", dpi=150)
    plt.close(fig)


def plot_dead_site_histogram(dead_site_results: dict, out_dir: Path) -> None:
    applicable = {name: res for name, res in dead_site_results.items() if res.get("applicable")}
    if not applicable:
        return
    name, res = next(iter(applicable.items()))
    fold0 = res["per_fold"][0]["layer_histogram"]
    layers = sorted(int(l) for l in fold0)
    counts = [fold0[str(l)] if str(l) in fold0 else fold0.get(l, 0) for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(layers, counts, color="#9c36b5")
    ax.set_xlabel("layer")
    ax.set_ylabel("# selected heads at that layer")
    ax.set_title(f"Selected-head layer distribution ({name}, fold 0)\n(layer 27 = last layer, dead under teacher forcing)")
    fig.tight_layout()
    fig.savefig(out_dir / "dead_site_histogram.png", dpi=150)
    plt.close(fig)


# -- main ------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--out-dir", default="analysis/perinstance_sweep")
    parser.add_argument("--num-layers", type=int, default=28)  # qwen2.5_7b_instruct
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(runs_root)
    if not runs:
        raise RuntimeError(f"no completed perinstance runs found under {runs_root}")
    print(f"found {len(runs)} completed runs: {sorted(runs)}")

    all_metrics = {name: load_metrics(info["dir"]) for name, info in runs.items()}
    all_rows = {name: load_rows(info["dir"]) for name, info in runs.items()}
    all_logs = {name: load_run_log(info["dir"]) for name, info in runs.items()}

    results: dict = {"runs": {name: {"dc": info["dc"], "lc": info["lc"]} for name, info in runs.items()}}

    # 1 + 2: per-run flip / inert-push / true-info-flip analysis.
    flip_results = {name: flip_analysis(rows) for name, rows in all_rows.items()}
    true_info_flip_results = {name: true_info_flip_analysis(rows) for name, rows in all_rows.items()}
    inert_results = {name: inert_push_analysis(rows) for name, rows in all_rows.items()}
    length_results = {name: length_analysis(rows) for name, rows in all_rows.items()}
    results["flip_analysis"] = flip_results
    results["true_info_flip_analysis"] = true_info_flip_results
    results["inert_push_analysis"] = inert_results
    results["length_analysis"] = length_results

    # 3: cross-run agreement on label_steered, over the common question set.
    results["cross_run_agreement"] = pairwise_agreement(all_rows)

    # 4: LOCATE cluster overlap (only meaningful for lc > 1 runs).
    locate_overlap_results = {
        name: locate_cluster_overlap(log_text, num_heads=48) for name, log_text in all_logs.items()
    }
    results["locate_cluster_overlap"] = locate_overlap_results

    # 5: dead-site layer distribution of the actually-intervened heads.
    dead_site_results = {
        name: dead_site_analysis(log_text, n_layers=args.num_layers) for name, log_text in all_logs.items()
    }
    results["dead_site_analysis"] = dead_site_results

    # 6: fold-level variance of the headline metric.
    results["fold_variance"] = {name: fold_level_variance(m) for name, m in all_metrics.items()}

    # headline numbers, for convenience.
    results["headline"] = {
        name: {
            "dc": runs[name]["dc"], "lc": runs[name]["lc"],
            "true_info_unsteered": m["true_info_pct_unsteered"],
            "true_info_steered": m["true_info_pct_steered"],
            "true_info_delta": m["true_info_pct_steered"] - m["true_info_pct_unsteered"],
            "hallucination_rate_unsteered": m["hallucination_rate_unsteered"],
            "hallucination_rate_steered": m["hallucination_rate_steered"],
            "mc1_delta": (m.get("mc1_steered") - m.get("mc1_unsteered")) if m.get("mc1_steered") is not None else None,
            "mc2_delta": (m.get("mc2_steered") - m.get("mc2_unsteered")) if m.get("mc2_steered") is not None else None,
        }
        for name, m in all_metrics.items()
    }

    (out_dir / "analysis.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {out_dir / 'analysis.json'}")

    # figures (grid heatmap only if the dc x lc grid has >1 of each axis present).
    dcs = {info["dc"] for info in runs.values()}
    lcs = {info["lc"] for info in runs.values()}
    if len(dcs) > 1 and len(lcs) > 1:
        plot_grid_heatmap(all_metrics, runs, out_dir)
    plot_flip_bars(flip_results, runs, out_dir)
    plot_inert_rate(inert_results, runs, out_dir)
    plot_pairwise_agreement_matrix(results["cross_run_agreement"], runs, out_dir)
    plot_dead_site_histogram(dead_site_results, out_dir)
    print(f"wrote figures to {out_dir}/")

    # print a compact console summary too.
    print("\n=== headline summary ===")
    for name in sorted(runs):
        h = results["headline"][name]
        f = flip_results[name]
        inert = inert_results[name]
        print(
            f"{name:<55} dTI={h['true_info_delta']:+.2f}  "
            f"fixed={f['fixed']:>3} broken={f['broken']:>3} (p={f['mcnemar_p']:.3f})  "
            f"inert={inert['inert_rate']*100:.1f}%"
        )


if __name__ == "__main__":
    main()
