# Scores diffusion_iti variants on every head without steering (cached exactly where diffusion_iti runs look, so the runs reuse them),
# then compares each variant's top heads with the heads REAL's code readers picked under LoFiT, the set that beat random heads.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.stats import spearmanr

from model_ctx import CACHE, FEATURES, MODEL_CONFIG, real_scores, run_metrics, save_report
from study_heads import load_scores
from src.config import load_config
from src.diffusion_iti.config import METHOD_CONFIG
from src.diffusion_iti.locate import denoiser_auroc
from src.protocol.data import fold_split, separate_by_question
from src.protocol.features import Features
from src.protocol.model import Geometry
from src.real_common.per_head import score_heads

POOL_RUNS = ("real_lofit", "real_lofit_nogru", "real_lofit_ar", "real_lofit_slotblind")
TOP = 32


def score_variant(sets: list, feats: Features, geom: Geometry, folds: list) -> dict:
    cfg = load_config("diffusion_iti", METHOD_CONFIG, "configs/diffusion_iti.yaml", MODEL_CONFIG, [f"diffusion_iti.{s}" for s in sets])
    p = cfg.protocol
    ctx = SimpleNamespace(cfg=cfg, cache_root=Path(cfg.cache_root), geom=geom, features=lambda: feats)
    out = {}
    for f in folds:
        tr, va, _ = fold_split(len(feats.separated_acts), p.num_fold, f, p.seed, p.val_ratio)
        out[f] = dict(score_heads(ctx, SimpleNamespace(index=f, train=tr, val=va), "diffusion_iti", denoiser_auroc, cfg.method))
    return out


def report(rankings: dict, folds: list) -> None:
    pool = {f: set().union(*({tuple(h) for h in json.loads(run_metrics(r).read_text())["folds"][f]["heads"]}
                             for r in POOL_RUNS if run_metrics(r).exists())) for f in folds}
    print(f"\nGood pool = every head steered by {', '.join(r for r in POOL_RUNS if run_metrics(r).exists())} "
          f"({'/'.join(str(len(pool[f])) for f in folds)} heads, fold {'/'.join(map(str, folds))}).")
    print(f"  {'ranking':24s} {'∩pool':>7s} {'layer':>6s} {'size':>6s} {'codes/slot':>10s} {'lin AUROC':>9s} {'ρ linear':>9s} {'ρ codes+LR':>10s} {'ρ REAL':>7s}")
    for name, by_fold in rankings.items():
        cells = []
        for f in folds:
            props, abl = load_scores(CACHE / "head_props" / f"fold{f}.json"), load_scores(CACHE / "real_ablation" / f"fold{f}.json")
            codes = load_scores(CACHE / "one_sided_codes" / f"fold{f}.json")
            d = by_fold[f]
            keys = sorted(d)
            top = set(sorted(d, key=d.get, reverse=True)[:TOP])
            med = lambda ref: np.median([ref[h] for h in top])
            rho = lambda ref: spearmanr([d[k] for k in keys], [ref[k] for k in keys])[0]
            cells.append([len(top & pool[f]), med(props["layer"]), med(props["norm"]), med(codes["codes_per_slot"]), med(abl["D"]),
                          rho(abl["D"]), rho(abl["B"]), rho(real_scores(f))])
        c = np.array(cells)
        m = c.mean(0)
        print(f"  {name:24s} {'/'.join(str(int(x)) for x in c[:, 0]):>7s} {m[1]:6.1f} {m[2]:6.2f} {m[3]:10.1f} {m[4]:9.3f} {m[5]:9.2f} {m[6]:10.2f} {m[7]:7.2f}")
    print(f"\n∩pool = of each ranking's top {TOP}, how many are in the good pool. layer/size/codes per slot/linear AUROC = medians over"
          " that top 32 (good pool: about 13 / 0.6 / 6.5 / 0.77). ρ = Spearman over all heads with a linear reader of the raw"
          " activations, with logistic regression on REAL's codes, and with REAL.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", action="append", default=[], metavar=("NAME", "KEY=VALUE"),
                        help="a name, then diffusion_iti settings, e.g. --variant ae8 compress=ae segments=8")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    save_report("diffusion_variants")
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], len(np.unique(z["question_idx"])))
    feats = Features(sep_acts, sep_labels, None)
    geom = Geometry(*z["head_wise"].shape[1:4])
    rankings = {"REAL": {f: real_scores(f) for f in args.folds},
                "REAL codes + LR": {f: load_scores(CACHE / "real_ablation" / f"fold{f}.json")["B"] for f in args.folds},
                "diffusion (current)": score_variant([], feats, geom, args.folds)}
    for name, *sets in args.variant:
        rankings[f"diffusion {name}"] = score_variant(sets, feats, geom, args.folds)
    report(rankings, args.folds)


if __name__ == "__main__":
    main()
