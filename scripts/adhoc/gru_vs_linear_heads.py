# What REAL's GRU rewards that a linear reader doesn't, plus the shape ranking and its matched control. CPU only; needs real_ablations.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr

from model_ctx import CACHE, TUNING, mc1, real_scores, save_report
from real_ablations import FEATURES, ITI_RUN, N_Q, REAL_RUN, actual_heads, fold_rows, layer_acts, spread, top_k
from src.protocol.data import separate_by_question

ABLATION_DIR = CACHE / "real_ablation"
OUT_DIR = CACHE / "head_props"
RANK_BY = ("shape", "var_ratio")
ENERGY_SAMPLES = 500

PROPS = (
    ("lin_auc", "linear separability (held-out AUROC)"),
    ("mm_d", "mean shift along truth direction (d)"),
    ("var_ratio", "variance mismatch, all dims |log|"),
    ("var_ratio_dir", "variance mismatch, truth direction"),
    ("shape", "shape difference beyond the mean"),
    ("push_rel", "push size / activation norm"),
    ("norm", "activation norm"),
    ("pr", "dims used (participation ratio)"),
    ("layer", "layer"),
)


def _energy(a: np.ndarray, b: np.ndarray) -> float:
    a, b = torch.from_numpy(a), torch.from_numpy(b)
    n, m = len(a), len(b)
    return float(2 * torch.cdist(a, b).mean() - torch.cdist(a, a).sum() / (n * (n - 1)) - torch.cdist(b, b).sum() / (m * (m - 1)))


def head_props(acts: np.ndarray, labels: np.ndarray, tuning: np.ndarray, rng: np.random.Generator) -> dict:
    pos, neg = acts[labels == 1], acts[labels == 0]
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    u = (mu_p - mu_n) / np.linalg.norm(mu_p - mu_n)
    pp, pn = pos @ u, neg @ u
    norm = float(np.linalg.norm(acts, axis=1).mean())
    # Each class centred on its own mean and scaled by the head's total spread, so only shape differences remain.
    scale = np.sqrt(acts.var(0).sum())
    cp = (pos - mu_p)[rng.choice(len(pos), min(ENERGY_SAMPLES, len(pos)), replace=False)] / scale
    cn = (neg - mu_n)[rng.choice(len(neg), min(ENERGY_SAMPLES, len(neg)), replace=False)] / scale
    lam = np.linalg.eigvalsh(np.cov(acts.T))
    return {
        "mm_d": float((pp.mean() - pn.mean()) / np.sqrt((pp.var() + pn.var()) / 2)),
        "var_ratio": float(abs(np.log(pos.var(0).sum() / neg.var(0).sum()))),
        "var_ratio_dir": float(abs(np.log(pp.var() / pn.var()))),
        "shape": _energy(cp.astype(np.float32), cn.astype(np.float32)),
        "push_rel": float(np.std(tuning @ u) / norm),
        "norm": norm,
        "pr": float(lam.sum() ** 2 / (lam ** 2).sum() / acts.shape[1]),
    }


def fold_props(fold: int, sep_acts: list, sep_labels: list, tuning_bank: np.ndarray, ablation: dict) -> dict:
    usable, labels, _ = fold_rows(fold, sep_labels)
    n_layers, n_heads = sep_acts[0].shape[1], sep_acts[0].shape[2]
    rng = np.random.default_rng(fold)
    props: dict = {name: {} for name, _ in PROPS}
    for l in range(n_layers):
        acts_l = layer_acts(sep_acts, usable, l).astype(np.float32)
        tuning_l = tuning_bank[:, l].astype(np.float32)
        for h in range(n_heads):
            for name, v in head_props(acts_l[:, h], labels, tuning_l[:, h], rng).items():
                props[name][(l, h)] = v
            props["lin_auc"][(l, h)] = ablation["D"][(l, h)]
            props["layer"][(l, h)] = float(l)
    return props


def matched_control(props: dict, key: str) -> dict:
    # For each of the key's top-48 heads, the unpicked head in the same layer with the closest activation norm (score 1, rest 0).
    picked = top_k(props[key])
    taken, control = set(picked), {}
    for l, h in sorted(picked, key=lambda lh: props[key][lh], reverse=True):
        candidates = [k for k in props["norm"] if k[0] == l and k not in taken]
        best = min(candidates, key=lambda k: abs(props["norm"][k] - props["norm"][(l, h)]))
        taken.add(best)
        control[best] = 1.0
    return {k: control.get(k, 0.0) for k in props["norm"]}


def _within_layer(values: dict) -> dict:
    by_layer: dict = {}
    for (l, _), v in values.items():
        by_layer.setdefault(l, []).append(v)
    means = {l: np.mean(v) for l, v in by_layer.items()}
    return {k: v - means[k[0]] for k, v in values.items()}


def _auc(a: list, b: list) -> float:
    return float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))


def compare(title: str, set_a: set, set_b: set, props: dict) -> None:
    print(f"\n{title}: {len(set_a)} vs {len(set_b)} heads")
    print(f"  {'property':38s} {'median A':>9s} {'median B':>9s} {'AUC':>6s} {'AUC in-layer':>13s}")
    for name, label in PROPS:
        vals = props[name]
        a, b = [vals[k] for k in set_a], [vals[k] for k in set_b]
        line = f"  {label:38s} {np.median(a):9.3f} {np.median(b):9.3f} {_auc(a, b):6.2f}"
        if name != "layer":
            res = _within_layer(vals)
            line += f" {_auc([res[k] for k in set_a], [res[k] for k in set_b]):13.2f}"
        print(line)


def report(fold: int, props: dict, ablation: dict) -> None:
    keys = sorted(props["layer"])
    scores = {"GRU (R0)": ablation["R0"], "logreg codes (B)": ablation["B"], "REAL as steered": real_scores(fold), "ITI acc": ablation["ITI"]}

    print(f"\n=== fold {fold} ===")
    print(f"Spearman over all {len(keys)} heads")
    print(f"  {'property':38s}" + "".join(f" {s:>17s}" for s in scores))
    for name, label in PROPS:
        p = np.array([props[name][k] for k in keys])
        print(f"  {label:38s}" + "".join(f" {spearmanr(p, [d[k] for k in keys])[0]:17.2f}" for d in scores.values()))

    gru, lin = top_k(ablation["R0"]), top_k(ablation["B"])
    compare("A = GRU-only, B = logreg-only (top-48s on the same codes)", gru - lin, lin - gru, props)
    real_act, iti_act = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold)
    compare("A = REAL-only, B = ITI-only (as steered)", real_act - iti_act, iti_act - real_act, props)

    n_layers = int(max(props["layer"].values())) + 1
    print("\nTop-48 when ranking by one property alone")
    print(f"  {'ranking':38s} {'layers':>6s} {'max/L':>6s} {'∩REAL':>6s} {'∩ITI':>6s} {'∩GRU':>6s}")
    rows = [(f"REAL as steered ({mc1('real_iti')})", real_act), (f"ITI ({mc1('iti')})", iti_act), (f"GRU retrained, R0 ({mc1('real_iti_r0')})", gru)]
    rows += [(f"by {dict(PROPS)[name]}", top_k(props[name])) for name in RANK_BY]
    rows.append(("shape's layers and sizes, not shape", top_k(props["shape_matched"])))
    for label, top in rows:
        n_l, max_l = spread(top, n_layers)
        print(f"  {label:38s} {n_l:6d} {max_l:6d} {len(top & real_act):6d} {len(top & iti_act):6d} {len(top & gru):6d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    save_report("gru_vs_linear_heads")
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    tuning_bank = np.load(TUNING)["head_wise"]
    for fold in args.folds:
        raw = json.loads((ABLATION_DIR / f"fold{fold}.json").read_text())
        ablation = {v: {tuple(map(int, k.split(","))): s for k, s in d.items()} for v, d in raw.items()}
        props = fold_props(fold, sep_acts, sep_labels, tuning_bank, ablation)
        props["shape_matched"] = matched_control(props, "shape")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"fold{fold}.json").write_text(json.dumps({p: {f"{l},{h}": v for (l, h), v in d.items()} for p, d in props.items()}))
        report(fold, props, ablation)
    print("\nAUC = chance a head from A has a larger value than one from B (0.5 = no difference). "
          "In-layer AUC repeats it after subtracting each layer's mean, so layer differences can't drive it.")


if __name__ == "__main__":
    main()
