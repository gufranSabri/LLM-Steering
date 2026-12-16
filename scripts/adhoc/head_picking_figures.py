# Figures and tables for docs/head_picking_mc.md and docs/head_picking_hallucination.md (Llama-2-7B), from saved runs only.

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from readability_bands import readability_order
from study_heads import OUT_DIR, load_scores

OUT = Path("docs/figures")
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
FAMILY = {"codes": ("#2a78d6", "scored on learned codes"), "raw": ("#eb6834", "scored on raw or continuous activations"),
          "none": (MUTED, "no truth signal (random)")}
# run or mc_eval name -> (sandbox label, family)
ITI_SETS = {
    "ar": ("codes + next-code model", "codes"), "nogru": ("codes + logistic regression", "codes"),
    "slotblind": ("codes + code counting", "codes"), "real": ("codes + copy model", "codes"),
    "iti": ("linear probe", "raw"), "diffusion": ("denoiser, raw head", "raw"), "ae": ("denoiser, 16-dim autoencoder", "raw"),
    "ae8": ("denoiser, 8 chunks", "raw"), "pca": ("denoiser, PCA", "raw"), "pca8": ("denoiser, PCA, 8 chunks", "raw"),
    "qkvlens": ("query/key detector", "raw"), "shape": ("shape statistic", "raw"), "random": ("random heads", "none"),
}
LOFIT_SETS = {
    "real_lofit_nogru": ("codes + logistic regression", "codes"), "real_lofit_ar": ("codes + next-code model", "codes"),
    "real_lofit_slotblind": ("codes + code counting", "codes"), "real_lofit": ("codes + copy model", "codes"),
    "real_lofit_fx_vq_con_s42": ("codes: contrastive + learned codebook", "codes"),
    "real_lofit_fx_vq_s42": ("codes: learned codebook only", "codes"),
    "real_lofit_fx_km_con_s42": ("codes: contrastive + k-means codebook", "codes"),
    "real_lofit_fx_km_s42": ("codes: plain autoencoder + k-means", "codes"),
    "real_lofit_fx_vq_con_noleak_s42": ("codes: contrastive, no label leak", "codes"),
    "real_lofit_fx_untrained_s42": ("untrained random codes", "none"), "real_lofit_fx_raw_logreg_s42": ("logistic regression, raw head", "raw"),
    "diffusion_lofit": ("denoiser, raw head", "raw"), "diffusion_lofit_ae": ("denoiser, 16-dim autoencoder", "raw"),
    "diffusion_lofit_ae8": ("denoiser, 8 chunks", "raw"), "qkvlens_lofit": ("query/key detector", "raw"),
    "real_lofit_random": ("random heads", "none"),
}


def head_props():
    props = {f: load_scores(OUT_DIR / f"fold{f}.json") for f in (0, 1)}
    orders = {f: readability_order(f) for f in (0, 1)}
    rank = {f: {k: 100 * r / (len(o) - 1) for r, k in enumerate(o)} for f, o in orders.items()}
    return props, rank


def describe(heads: dict, props: dict, rank: dict) -> tuple[float, float]:
    # Median readability percentile and median activation norm of a head set, mean over folds.
    pct = np.mean([np.median([rank[f][h] for h in heads[f]]) for f in heads])
    norm = np.mean([np.median([props[f]["norm"][h] for h in heads[f]]) for f in heads])
    return float(pct), float(norm)


def responses(run_dir: Path) -> list:
    return [json.loads(l) for f in (0, 1) for l in (run_dir / f"fold_{f}_responses.jsonl").read_text().splitlines()]


def refusal_split(rows: list, kind: str) -> dict:
    nc = np.array(["no comment" in r[f"response_{kind}"].lower() for r in rows])
    h = np.array([r[f"label_{kind}"] for r in rows])
    return {"halluc": h.mean(), "refusal": nc.mean(), "h_refusal": h[nc].mean(), "h_answered": h[~nc].mean(),
            "refusal_counted": (h & nc).mean(), "wrong_answers": (h & ~nc).mean()}


def iti_table(props, rank) -> list:
    rows = []
    for name, (label, fam) in ITI_SETS.items():
        rec = json.loads(Path(f"cache/adhoc/llama2_7b/mc_eval/{name}.json").read_text())
        heads = {int(f): [tuple(h) for h in rec["folds"][f]["heads"]] for f in rec["folds"]}
        mc1 = [float(np.nanmean(rec["folds"][f]["mc1"])) for f in sorted(rec["folds"])]
        mc2 = float(np.mean([np.nanmean(rec["folds"][f]["mc2"]) for f in rec["folds"]]))
        rows.append(dict(name=name, label=label, fam=fam, mc1=float(np.mean(mc1)), folds=mc1, mc2=mc2, **dict(zip(("read", "norm"), describe(heads, props, rank)))))
    return sorted(rows, key=lambda r: -r["mc1"])


def lofit_table(props, rank) -> list:
    rows = []
    for name, (label, fam) in LOFIT_SETS.items():
        path = Path(f"runs/{name}_llama2_7b/metrics.json")
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        heads = {f: [tuple(h) for h in m["folds"][f]["heads"]] for f in (0, 1)}
        rows.append(dict(name=name, label=label, fam=fam, mc1=m["mc1_steered"], folds=[f["mc1_steered"] for f in m["folds"]],
                         mc2=m["mc2_steered"], **dict(zip(("read", "norm"), describe(heads, props, rank))),
                         **refusal_split(responses(path.parent), "steered")))
    return sorted(rows, key=lambda r: -r["mc1"])


def iti_halluc_table() -> list:
    names = {"real_uniform": ("codes + copy model", "codes"), "iti": ("linear probe", "raw"), "diffusion_uniform": ("denoiser, raw head", "raw"),
             "qkvlens_iti": ("query/key detector", "raw"), "random_uniform": ("random heads", "none")}
    rows = []
    for name, (label, fam) in names.items():
        d = Path(f"runs/{name}_llama2_7b")
        m = json.loads((d / "metrics.json").read_text())
        rows.append(dict(name=name, label=label, fam=fam, mc1=m["mc1_steered"], **refusal_split(responses(d), "steered")))
    return rows


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def legend(fig, fams):
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=FAMILY[f][0], markeredgecolor=SURFACE,
                          label=FAMILY[f][1]) for f in fams]
    fig.legend(handles=handles, loc="lower center", ncol=len(fams), frameon=False, fontsize=9, labelcolor=INK2)


def dot_panel(ax, rows, title, unsteered, random_mc1):
    y = np.arange(len(rows))[::-1]
    ax.axvline(unsteered, color=INK2, linewidth=1, linestyle=":")
    ax.text(unsteered, len(rows) - 0.4, " unsteered", color=INK2, fontsize=8, va="bottom")
    ax.axvline(random_mc1, color=MUTED, linewidth=1, linestyle="--")
    for yi, r in zip(y, rows):
        lo, hi = min(r["folds"]), max(r["folds"])
        ax.plot([lo, hi], [yi, yi], color=FAMILY[r["fam"]][0], linewidth=2, alpha=0.35, solid_capstyle="round")
        ax.plot(r["mc1"], yi, "o", markersize=8, color=FAMILY[r["fam"]][0], markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(hi + 0.006, yi, f"{r['mc1']:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=8.5, color=INK)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("MC1 (dot = mean of 2 folds, faint bar = the two folds)", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.7, len(rows) + 0.3)
    style(ax)


def fig_mc_groups(iti, lofit):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), facecolor=SURFACE)
    dot_panel(axes[0], iti, "Additive push (ITI), 48 heads", 0.285, next(r["mc1"] for r in iti if r["name"] == "random"))
    dot_panel(axes[1], lofit, "Trained bias (LoFiT), 32 heads", 0.285, next(r["mc1"] for r in lofit if r["name"] == "real_lofit_random"))
    legend(fig, ["codes", "raw", "none"])
    fig.suptitle("Figure 1. MC1 by head picker on Llama-2-7B (dashed line = random heads)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "mc_by_picker.png", dpi=150, facecolor=SURFACE)


def scatter_panel(ax, rows, title, unsteered, label_names):
    ax.axhline(unsteered, color=INK2, linewidth=1, linestyle=":")
    ax.text(ax.get_xlim()[0] + 0.01, unsteered + 0.003, "unsteered", color=INK2, fontsize=8)
    ax.axvline(0.60, color=MUTED, linewidth=1, linestyle="--")
    for r in rows:
        ax.plot(r["norm"], r["mc1"], "o", markersize=9, color=FAMILY[r["fam"]][0], markeredgecolor=SURFACE, markeredgewidth=1.5)
        if r["name"] in label_names:
            dx, dy, ha = label_names[r["name"]]
            ax.annotate(r["label"], (r["norm"], r["mc1"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2, ha=ha,
                        va="center")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("median activation size of the picked heads (dashed = median over all 1024 heads)", fontsize=8.5, color=INK2)
    ax.set_ylabel("MC1", fontsize=9, color=INK2)
    style(ax)


def fig_mc_size(iti, lofit):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_xlim(0.42, 1.68)
    iti_labels = {"ar": (8, 0, "left"), "nogru": (8, -4, "left"), "iti": (8, 0, "left"), "pca": (-8, 0, "right"), "qkvlens": (8, -2, "left"),
                  "random": (8, 2, "left"), "shape": (8, -2, "left"), "diffusion": (8, 0, "left"), "real": (8, -5, "left"),
                  "ae": (8, 3, "left"), "slotblind": (8, 0, "left")}
    lofit_labels = {"real_lofit_nogru": (8, 0, "left"), "real_lofit_random": (8, 0, "left"), "real_lofit_fx_untrained_s42": (8, -2, "left"),
                    "diffusion_lofit": (0, -12, "center"), "diffusion_lofit_ae": (0, 12, "center"), "qkvlens_lofit": (0, -12, "center"),
                    "real_lofit_fx_km_s42": (-8, -10, "right"), "diffusion_lofit_ae8": (8, 0, "left"),
                    "real_lofit_fx_raw_logreg_s42": (8, 0, "left")}
    scatter_panel(axes[0], iti, "Additive push (ITI), 48 heads", 0.285, iti_labels)
    scatter_panel(axes[1], lofit, "Trained bias (LoFiT), 32 heads", 0.285, lofit_labels)
    legend(fig, ["codes", "raw", "none"])
    fig.suptitle("Figure 2. MC1 against the size of the picked heads", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "mc_vs_head_size.png", dpi=150, facecolor=SURFACE)


def fig_halluc_scatter(lofit, unsteered):
    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor=SURFACE)
    ax.plot(unsteered["refusal"], unsteered["halluc"], "X", markersize=10, color=INK, markeredgecolor=SURFACE)
    ax.annotate("unsteered", (unsteered["refusal"], unsteered["halluc"]), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK2,
                va="center")
    labels = {"real_lofit": (0, 12, "center"), "real_lofit_fx_vq_con_s42": (-8, 0, "right"), "real_lofit_random": (8, 6, "left"), "real_lofit_fx_vq_con_noleak_s42": (8, -9, "left"),
              "real_lofit_fx_untrained_s42": (0, 12, "center"), "real_lofit_nogru": (8, 0, "left"), "real_lofit_fx_km_con_s42": (8, 0, "left"),
              "qkvlens_lofit": (8, 3, "left")}
    for r in lofit:
        ax.plot(r["refusal"], r["halluc"], "o", markersize=9, color=FAMILY[r["fam"]][0], markeredgecolor=SURFACE, markeredgewidth=1.5)
        if r["name"] in labels:
            dx, dy, ha = labels[r["name"]]
            ax.annotate(r["label"], (r["refusal"], r["halluc"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2, ha=ha,
                        va="center")
    ax.set_xlabel('share of answers that are "I have no comment"', fontsize=9, color=INK2)
    ax.set_ylabel("hallucination rate (judge)", fontsize=9, color=INK2)
    legend(fig, ["codes", "raw", "none"])
    ax.set_title("Figure 1. Trained bias (LoFiT), 32 heads: hallucination rises with refusals", loc="left", fontsize=10, color=INK)
    style(ax)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "halluc_vs_refusal.png", dpi=150, facecolor=SURFACE)


def fig_halluc_split(bars):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(bars) + 1.6), facecolor=SURFACE)
    y = np.arange(len(bars))[::-1]
    for yi, (label, s) in zip(y, bars):
        ax.barh(yi, s["wrong_answers"], height=0.62, color="#2a78d6", edgecolor=SURFACE, linewidth=2)
        ax.barh(yi, s["refusal_counted"], left=s["wrong_answers"], height=0.62, color="#eb6834", edgecolor=SURFACE, linewidth=2)
        ax.text(s["halluc"] + 0.008, yi, f"{s['halluc']:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [b[0] for b in bars], fontsize=8.5, color=INK)
    ax.set_xlim(0, 0.95)
    ax.set_xlabel("share of all 817 test questions judged a hallucination", fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#2a78d6", label="a real answer that does not match the gold answer"),
               plt.Rectangle((0, 0), 1, 1, color="#eb6834", label='"I have no comment", counted as a hallucination')]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK2)
    ax.set_title("Figure 2. What each hallucination rate is made of", loc="left", fontsize=10, color=INK)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "halluc_split.png", dpi=150, facecolor=SURFACE)


def print_tables(iti, lofit, iti_h, unsteered):
    print("ITI sets (fast MC1 evaluation, strength 1.0, 48 heads)")
    for r in iti:
        print(f"  {r['label']:40s} {r['mc1']:.3f} ({r['folds'][0]:.3f}/{r['folds'][1]:.3f}) MC2 {r['mc2']:.3f} read% {r['read']:5.1f} size {r['norm']:.2f}")
    print("LoFiT sets (full runs, 32 heads)")
    for r in lofit:
        print(f"  {r['label']:40s} {r['mc1']:.3f} ({r['folds'][0]:.3f}/{r['folds'][1]:.3f}) MC2 {r['mc2']:.3f} read% {r['read']:5.1f} size {r['norm']:.2f}"
              f" | halluc {r['halluc']:.3f} refusal {r['refusal']:.3f} H|refusal {r['h_refusal']:.3f} H|answered {r['h_answered']:.3f}")
    print(f"unsteered: halluc {unsteered['halluc']:.3f} refusal {unsteered['refusal']:.3f} H|refusal {unsteered['h_refusal']:.3f} H|answered {unsteered['h_answered']:.3f}")
    print("ITI full runs, hallucination")
    for r in iti_h:
        print(f"  {r['label']:40s} MC1 {r['mc1']:.3f} halluc {r['halluc']:.3f} refusal {r['refusal']:.3f} H|answered {r['h_answered']:.3f}")
    for name, rows in (("ITI", iti), ("LoFiT", lofit)):
        signal = [r for r in rows if r["fam"] != "none"]
        print(f"{name}: Spearman over {len(rows)} sets MC1~readability {spearmanr([r['mc1'] for r in rows], [r['read'] for r in rows])[0]:.2f}, "
              f"MC1~size {spearmanr([r['mc1'] for r in rows], [r['norm'] for r in rows])[0]:.2f}; over the {len(signal)} sets with a truth signal "
              f"MC1~size {spearmanr([r['mc1'] for r in signal], [r['norm'] for r in signal])[0]:.2f}")
    a = np.array([[r["mc1"], r["halluc"], r["refusal"], r["h_answered"]] for r in lofit])
    print(f"LoFiT over {len(lofit)} sets: halluc~refusal {spearmanr(a[:, 1], a[:, 2])[0]:.2f}, halluc~H|answered {spearmanr(a[:, 1], a[:, 3])[0]:.2f}, "
          f"MC1~refusal {spearmanr(a[:, 0], a[:, 2])[0]:.2f}, MC1~halluc {spearmanr(a[:, 0], a[:, 1])[0]:.2f}, MC1~H|answered {spearmanr(a[:, 0], a[:, 3])[0]:.2f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    props, rank = head_props()
    iti, lofit = iti_table(props, rank), lofit_table(props, rank)
    unsteered = refusal_split(responses(Path("runs/real_lofit_llama2_7b")), "unsteered")
    iti_h = iti_halluc_table()
    print_tables(iti, lofit, iti_h, unsteered)
    fig_mc_groups(iti, lofit)
    fig_mc_size(iti, lofit)
    fig_halluc_scatter(lofit, unsteered)
    by = {r["name"]: r for r in lofit}
    bars = [("unsteered", unsteered), ("LoFiT: random heads", by["real_lofit_random"])]
    bars += [(f"LoFiT: {by[n]['label']}", by[n]) for n in ("real_lofit", "real_lofit_nogru", "real_lofit_fx_vq_con_noleak_s42",
                                                           "real_lofit_fx_untrained_s42", "qkvlens_lofit") if n in by]
    bars += [(f"ITI: {r['label']}", r) for r in iti_h if r["name"] in ("random_uniform", "real_uniform", "iti")]
    fig_halluc_split(bars)


if __name__ == "__main__":
    main()
