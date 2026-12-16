# REAL with the paper's GRU (Eq. 8: predict code u from codes 1..u-1) next to the released one that copies; same codes and seeds as R0.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

from one_sided_heads import CODES_DIR, _gru_halves, compare_groups, load_bank, real_codes, score_all_heads
from real_ablations import ITI_RUN, REAL_RUN, actual_heads, fold_rows, layer_acts, spread, top_k
from model_ctx import CACHE, real_scores, released_scores, run_metrics, save_report
from study_heads import load_scores
from src.real_common.vqae import GRUPrior, set_global_determinism

OUT_DIR = CACHE / "real_autoregressive"
ABLATION_DIR = CACHE / "real_ablation"
SHAPE_RUN = run_metrics("real_iti_shape")
MEASURES = (
    ("copy", "released GRU (copies its input)"),
    ("AR", "paper's GRU (predicts the next code)"),
    ("copy_T", "released GRU, true half alone"),
    ("AR_T", "paper's GRU, true half alone"),
    ("copy_U", "released GRU, false half alone"),
    ("AR_U", "paper's GRU, false half alone"),
)


class ShiftedPrior(GRUPrior):
    # A start token (index codebook_size) goes first, so position u sees codes 1..u-1 only.
    def __init__(self, seq_len: int, codebook_size: int):
        super().__init__(seq_len=seq_len, codebook_size=codebook_size)
        self.token_embedding = nn.Embedding(codebook_size + 1, self.hidden_dim)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        start = torch.full_like(indices[:, :1], self.token_embedding.num_embeddings - 1)
        return super().forward(torch.cat([start, indices[:, :-1]], 1))


def score_head(layer: int, head: int, acts: np.ndarray, labels: np.ndarray):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t0 = time.time()
    pos_onehot, neg_onehot, job_seed = real_codes(layer, head, acts, labels)
    out = {}
    for name, prior_cls in (("copy", GRUPrior), ("AR", ShiftedPrior)):
        set_global_determinism(job_seed + 7)
        lp_t, lp_u, *_, y_te = _gru_halves(pos_onehot, neg_onehot, job_seed + 31, prior_cls)
        out[name] = float(roc_auc_score(y_te, lp_t - lp_u))
        out[f"{name}_T"] = float(roc_auc_score(y_te, lp_t))
        out[f"{name}_U"] = float(roc_auc_score(y_te, -lp_u))
    return layer, head, out, time.time() - t0


def check_copy(values: dict, folds: list) -> None:
    for f in folds:
        r0 = load_scores(ABLATION_DIR / f"fold{f}.json")["R0"]
        keys = sorted(values[f]["copy"])
        diff = np.abs(np.array([values[f]["copy"][k] - r0[k] for k in keys]))
        print(f"harness check, fold {f}: released GRU rerun vs cached R0: identical on {np.mean(diff < 1e-9):.0%} of heads, "
              f"max |diff| {diff.max():.3g}")


def ranking_table(values: dict, folds: list) -> None:
    for f in folds:
        abl = load_scores(ABLATION_DIR / f"fold{f}.json")
        real_run, iti_run = actual_heads(REAL_RUN, f), actual_heads(ITI_RUN, f)
        shape_run = actual_heads(SHAPE_RUN, f) if SHAPE_RUN.exists() else set()
        copy_top = top_k(values[f]["copy"])
        real, released = real_scores(f), released_scores(f)
        rows = [("REAL as steered", real)]
        if released is not None and released != real:
            rows.append(("REAL released ranking", released))
        rows += [("released GRU, rerun (R0)", values[f]["copy"]), ("paper's GRU (AR)", values[f]["AR"])]
        if (CODES_DIR / f"fold{f}.json").exists():
            rows.append(("slot-aware code counts", load_scores(CODES_DIR / f"fold{f}.json")["slot_auc"]))
        rows.append(("ITI probe accuracy", abl["ITI"]))
        keys = sorted(abl["ITI"])
        n_layers = max(l for l, _ in keys) + 1
        print(f"\n=== fold {f}: top-48 of each ranking ===")
        print(f"  {'ranking':28s} {'∩REAL':>6s} {'∩ITI':>6s} {'∩shape':>7s} {'∩R0':>5s} {'layers':>7s} {'max/L':>6s} "
              f"{'ρ ITI':>6s} {'ρ R0':>6s} {'median':>7s}")
        for name, s in rows:
            top = iti_run if name.startswith("ITI") else top_k(s)
            n_l, max_l = spread(top, n_layers)
            vec = [s[k] for k in keys]
            print(f"  {name:28s} {len(top & real_run):6d} {len(top & iti_run):6d} {len(top & shape_run):7d} {len(top & copy_top):5d} "
                  f"{n_l:7d} {max_l:6d} {spearmanr(vec, [abl['ITI'][k] for k in keys])[0]:6.2f} "
                  f"{spearmanr(vec, [values[f]['copy'][k] for k in keys])[0]:6.2f} {np.median(vec):7.3f}")


def smoke() -> None:
    sep_acts, sep_labels = load_bank()
    usable, labels, _ = fold_rows(0, sep_labels)
    _, _, out, dt = score_head(16, 13, layer_acts(sep_acts, usable, 16)[:, 13], labels)
    r0 = load_scores(ABLATION_DIR / "fold0.json")["R0"][(16, 13)]
    print(f"smoke: fold 0 layer 16 head 13 in {dt:.1f}s (cached R0 {r0:.6f})")
    for k, v in out.items():
        print(f"  {k:8s} {v:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="score fold 0 layer 16 head 13 in-process, print it, and exit")
    args = parser.parse_args()

    if args.smoke:
        smoke()
        return
    save_report("real_autoregressive")
    if args.recompute:
        for f in args.folds:
            (OUT_DIR / f"fold{f}.json").unlink(missing_ok=True)
    score_all_heads(args.folds, args.workers, score_head, OUT_DIR, "VQ-AE + released and paper GRUs")
    values = {f: load_scores(OUT_DIR / f"fold{f}.json") for f in args.folds}

    check_copy(values, args.folds)
    ranking_table(values, args.folds)
    compare_groups(values, args.folds, MEASURES)
    print("\n∩ = heads shared with the 48 each run steered with (REAL, ITI, shape) or with R0's top 48. "
          "ρ = Spearman over all heads. Group AUC = chance a REAL-only head scores higher (0.5 = no difference).")
    print("\nTo steer with the paper's GRU: python3 scripts/adhoc/export_head_sets.py ar=real_autoregressive:AR, then "
          "bash scripts/run.sh <model> real_iti real_iti_ar_<tag> --set real_iti.head_sorted_dir=cache/head_sets/<alias>/ar")


if __name__ == "__main__":
    main()
