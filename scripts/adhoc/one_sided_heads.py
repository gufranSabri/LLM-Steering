# Is REAL's head score one-sided? Default: one Gaussian per class per head; --codes: REAL's GRU split into true/false halves.

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from real_ablations import CODEBOOK, CPU, FEATURES, N_Q, SEED, UNITS, _codes, _real_split, fold_rows, layer_acts
from model_ctx import CACHE, real_scores, save_report
from study_heads import _mean_logp, exclusive_groups, group_stats, load_scores, save_scores, set_medians
from study_selection import _zrank
from src._vendor.progress import progress
from src.protocol.data import separate_by_question
from src.real_common.vqae import GRUPrior, mix_seed, set_global_determinism, train_one_block

GAUSS_DIR = CACHE / "one_sided"
CODES_DIR = CACHE / "one_sided_codes"
ABLATION_DIR = CACHE / "real_ablation"
GAUSS = (
    ("auc_T", "true-only density AUROC"),
    ("auc_U", "false-only density AUROC"),
    ("sided", "true-only minus false-only AUROC"),
    ("abs_sided", "|true-only minus false-only|"),
    ("one_sided_share", "share carried by one side (0 = both)"),
    ("auc_qda", "two-Gaussian AUROC"),
    ("qda_gain", "two-Gaussian minus linear AUROC"),
    ("spread_log", "log spread true/false, all dims"),
    ("spread_log_u", "log spread true/false, truth dir"),
    ("spread_log_perp", "log spread true/false, other dims"),
)
CODES = (
    ("gru_auc", "GRU AUROC (should equal R0)"),
    ("gru_auc_T", "GRU true-only AUROC"),
    ("gru_auc_U", "GRU false-only AUROC"),
    ("gru_sided", "GRU true-only minus false-only"),
    ("gru_abs_sided", "|GRU true-only minus false-only|"),
    ("cnt_auc", "slot-blind count AUROC"),
    ("cnt_auc_T", "slot-blind count true-only AUROC"),
    ("cnt_auc_U", "slot-blind count false-only AUROC"),
    ("slot_auc", "slot-aware count AUROC"),
    ("slot_loss", "slot-aware minus slot-blind AUROC"),
    ("ppl_log", "log codes used true/false"),
    ("codes_per_slot", "codes used per slot (of 32)"),
)
LABEL = dict(GAUSS) | dict(CODES)


def _logpdf(fit: np.ndarray, x: np.ndarray) -> np.ndarray:
    lw = LedoitWolf().fit(fit)
    diff = x - lw.location_
    return -0.5 * (np.einsum("ij,jk,ik->i", diff, lw.precision_, diff) + np.linalg.slogdet(lw.covariance_)[1])


def gauss_measures(acts: np.ndarray, labels: np.ndarray, layer: int, head: int, lin_auc: float) -> dict:
    pos, neg = acts[labels == 1], acts[labels == 0]
    ptr, pte, ntr, nte = _real_split(len(pos), len(neg), mix_seed(SEED, layer, head) + 31)
    fit_t, fit_u = pos[ptr], neg[ntr]
    test = np.r_[pos[pte], neg[nte]]
    y = np.r_[np.ones(len(pte)), np.zeros(len(nte))]
    lp_t, lp_u = _logpdf(fit_t, test), _logpdf(fit_u, test)
    auc_t, auc_u = roc_auc_score(y, lp_t), roc_auc_score(y, -lp_u)
    auc_q = roc_auc_score(y, lp_t - lp_u)

    u = fit_t.mean(0) - fit_u.mean(0)
    u /= np.linalg.norm(u)
    var_t, var_u = fit_t.var(0).sum(), fit_u.var(0).sum()
    vt_u, vu_u = (fit_t @ u).var(), (fit_u @ u).var()
    denom = abs(auc_t - 0.5) + abs(auc_u - 0.5)
    return {
        "auc_T": auc_t, "auc_U": auc_u, "sided": auc_t - auc_u, "abs_sided": abs(auc_t - auc_u),
        "one_sided_share": abs(auc_t - auc_u) / denom if denom > 0 else 0.0,
        "auc_qda": auc_q, "qda_gain": auc_q - lin_auc,
        "spread_log": np.log(var_t / var_u), "spread_log_u": np.log(vt_u / vu_u),
        "spread_log_perp": np.log((var_t - vt_u) / (var_u - vu_u)),
    }


def _gru_halves(pos_onehot: torch.Tensor, neg_onehot: torch.Tensor, rng_seed: int, prior_cls=GRUPrior):
    # train_and_evaluate_prior (vqae.py:213-280) step for step, but returning each prior's mean log-prob on the held-out rows.
    pos_idx, neg_idx = pos_onehot.argmax(-1), neg_onehot.argmax(-1)
    split_gen = torch.Generator(device="cpu").manual_seed((rng_seed + 101) % (2**31 - 1))
    dl_gen = torch.Generator(device="cpu").manual_seed((rng_seed + 202) % (2**31 - 1))
    pos_perm = torch.randperm(len(pos_idx), generator=split_gen)
    n_tr_pos = max(1, min(int(0.8 * len(pos_idx)), len(pos_idx) - 1))
    neg_perm = torch.randperm(len(neg_idx), generator=split_gen)
    n_tr_neg = max(1, min(int(0.8 * len(neg_idx)), len(neg_idx) - 1))
    pos_tr, pos_te = pos_idx[pos_perm[:n_tr_pos]], pos_idx[pos_perm[n_tr_pos:]]
    neg_tr, neg_te = neg_idx[neg_perm[:n_tr_neg]], neg_idx[neg_perm[n_tr_neg:]]
    n_eval = min(len(pos_te), len(neg_te))
    pos_te, neg_te = pos_te[:n_eval], neg_te[:n_eval]

    dl_pos = DataLoader(TensorDataset(pos_tr), batch_size=32, shuffle=True, num_workers=0, generator=dl_gen)
    dl_neg = DataLoader(TensorDataset(neg_tr), batch_size=32, shuffle=True, num_workers=0, generator=dl_gen)
    prior_t = prior_cls(seq_len=UNITS, codebook_size=CODEBOOK)
    prior_u = prior_cls(seq_len=UNITS, codebook_size=CODEBOOK)
    opt_t = torch.optim.AdamW(prior_t.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999))
    opt_u = torch.optim.AdamW(prior_u.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999))
    for _ in range(10):
        for prior, opt, loader in ((prior_t, opt_t, dl_pos), (prior_u, opt_u, dl_neg)):
            prior.train()
            for (tgt,) in loader:
                b, l = tgt.shape
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(prior(tgt).view(b * l, -1), tgt.reshape(-1)).backward()
                torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
                opt.step()
    test = torch.cat([pos_te, neg_te])
    return (_mean_logp(prior_t.eval(), test), _mean_logp(prior_u.eval(), test),
            pos_tr.numpy(), neg_tr.numpy(), test.numpy(), np.r_[np.ones(n_eval), np.zeros(n_eval)])


def _count_logp(train: np.ndarray, test: np.ndarray, slot_aware: bool) -> np.ndarray:
    if slot_aware:
        counts = np.stack([np.bincount(train[:, g], minlength=CODEBOOK) for g in range(UNITS)]) + 1.0
        return np.log(counts / counts.sum(1, keepdims=True))[np.arange(UNITS), test].mean(1)
    counts = np.bincount(train.ravel(), minlength=CODEBOOK) + 1.0
    return np.log(counts / counts.sum())[test].mean(1)


def _ppl(codes: np.ndarray) -> float:
    p = np.bincount(codes.ravel(), minlength=CODEBOOK) / codes.size
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def real_codes(layer: int, head: int, acts: np.ndarray, labels: np.ndarray):
    # REAL's VQ-AE with R0's seeds; returns one-hot codes for the true and false rows, and the head's job seed.
    job_seed = mix_seed(SEED, layer, head)
    x, y = torch.as_tensor(acts, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.long)
    set_global_determinism(job_seed)
    vq = train_one_block(x, y, epochs=20, lr=1e-3, batch_size=32, num_embeddings=CODEBOOK, n_features=UNITS, head_dim=x.shape[1],
                         c_loss_scale=1e-3, min_pplx_ratio=0.0, patience=30, device=CPU, rng_seed=job_seed + 21)[0]
    return (*_codes(vq, x, y == 1, y == 0), job_seed)


def code_measures(layer: int, head: int, acts: np.ndarray, labels: np.ndarray):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t0 = time.time()
    pos_onehot, neg_onehot, job_seed = real_codes(layer, head, acts, labels)
    set_global_determinism(job_seed + 7)
    lp_t, lp_u, tr_t, tr_u, test, y_te = _gru_halves(pos_onehot, neg_onehot, job_seed + 31)

    auc = lambda s: float(roc_auc_score(y_te, s))
    cnt_t, cnt_u = _count_logp(tr_t, test, False), _count_logp(tr_u, test, False)
    slot_t, slot_u = _count_logp(tr_t, test, True), _count_logp(tr_u, test, True)
    all_codes = np.r_[pos_onehot.argmax(-1).numpy(), neg_onehot.argmax(-1).numpy()]
    out = {
        "gru_auc": auc(lp_t - lp_u), "gru_auc_T": auc(lp_t), "gru_auc_U": auc(-lp_u),
        "cnt_auc": auc(cnt_t - cnt_u), "cnt_auc_T": auc(cnt_t), "cnt_auc_U": auc(-cnt_u),
        "slot_auc": auc(slot_t - slot_u),
        "ppl_log": float(np.log(_ppl(tr_t) / _ppl(tr_u))),
        "codes_per_slot": float(np.mean([_ppl(all_codes[:, g]) for g in range(UNITS)])),
    }
    out["gru_sided"] = out["gru_auc_T"] - out["gru_auc_U"]
    out["gru_abs_sided"] = abs(out["gru_sided"])
    out["slot_loss"] = out["slot_auc"] - out["cnt_auc"]
    return layer, head, out, time.time() - t0


def load_bank():
    z = np.load(FEATURES)
    return separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)


def compute_gauss(folds: list) -> None:
    sep_acts, sep_labels = load_bank()
    n_layers, n_heads = sep_acts[0].shape[1:3]
    for f in folds:
        lin = load_scores(ABLATION_DIR / f"fold{f}.json")["D"]
        usable, labels, _ = fold_rows(f, sep_labels)
        out = {k: {} for k, _ in GAUSS}
        for l in progress(range(n_layers), desc=f"fold {f}: Gaussian measures (layers)", ncols=100):
            acts_l = layer_acts(sep_acts, usable, l).astype(np.float64)
            for h in range(n_heads):
                for k, v in gauss_measures(acts_l[:, h], labels, l, h, lin[(l, h)]).items():
                    out[k][(l, h)] = float(v)
        save_scores(GAUSS_DIR / f"fold{f}.json", out)


def score_all_heads(folds: list, workers: int, fn, out_dir: Path, desc: str) -> None:
    # fn(layer, head, acts, labels) -> (layer, head, {key: value}, seconds); one process per head, one file per fold.
    sep_acts, sep_labels = load_bank()
    n_layers, n_heads = sep_acts[0].shape[1:3]
    for f in folds:
        if (out_dir / f"fold{f}.json").exists():
            continue
        usable, labels, _ = fold_rows(f, sep_labels)
        out: dict = {}
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = []
            for l in range(n_layers):
                acts_l = layer_acts(sep_acts, usable, l)
                futs += [ex.submit(fn, l, h, acts_l[:, h], labels) for h in range(n_heads)]
            bar = progress(None, total=len(futs), desc=f"fold {f}: {desc} (heads, {workers} workers)", ncols=100)
            for fut in as_completed(futs):
                l, h, vals, _ = fut.result()
                for k, v in vals.items():
                    out.setdefault(k, {})[(l, h)] = v
                bar.update(1)
            bar.close()
        print(f"fold {f}: {len(futs)} heads in {time.time() - t0:.0f}s")
        save_scores(out_dir / f"fold{f}.json", out)


def compute_codes(folds: list, workers: int) -> None:
    score_all_heads(folds, workers, code_measures, CODES_DIR, "VQ-AE + GRU halves")


def compare_groups(values: dict, folds: list, measures: tuple) -> None:
    groups = {f: exclusive_groups(f) for f in folds}
    stats = group_stats(values, [k for k, _ in measures], groups, folds)
    sizes = ", ".join(f"fold {f}: {len(groups[f][0])} vs {len(groups[f][1])}" for f in folds)
    print(f"\n=== 1. REAL-only vs ITI-only heads ({sizes}); values per fold {'/'.join(map(str, folds))} ===")
    print(f"  {'measure':40s} {'REAL-only med':>15s} {'ITI-only med':>15s} {'AUC':>11s} {'in-layer AUC':>13s} {'q':>13s}")
    for key, label in measures:
        s = [stats[key][f] for f in folds]
        fmt = lambda i, spec: "/".join(format(x[i], spec) for x in s)
        print(f"  {label:40s} {fmt(0, '.3g'):>15s} {fmt(1, '.3g'):>15s} {fmt(2, '.2f'):>11s} {fmt(3, '.2f'):>13s} {fmt(4, '.0e'):>13s}")


def tight_class(values: dict, folds: list, cols: tuple) -> None:
    print("\n=== 2. Which class carries it: share of heads (fold " + "/".join(map(str, folds)) + ") ===")
    print(f"  {'heads':12s}" + "".join(f" {label:>26s}" for _, _, _, label in cols))
    for name, pick in (("REAL-only", 0), ("ITI-only", 1), ("all", None)):
        cells = []
        for key, sign, centre, _ in cols:
            shares = []
            for f in folds:
                heads = values[f][key].keys() if pick is None else exclusive_groups(f)[pick]
                shares.append(np.mean([sign * (values[f][key][h] - centre) > 0 for h in heads]))
            cells.append("/".join(f"{s:.2f}" for s in shares))
        print(f"  {name:12s}" + "".join(f" {c:>26s}" for c in cells))


def _residual(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    X = np.c_[np.ones(len(y)), controls]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def track_scores(values: dict, folds: list, measures: tuple) -> None:
    print("\n=== 3. Across all heads: Spearman with each head score, raw | after removing layer and linear AUROC ===")
    print(f"  {'measure':40s}" + "".join(f" {n + ' raw':>14s} {n + ' partial':>16s}" for n in ("REAL", "R0", "ITI")))
    for key, label in measures:
        cells = []
        for name in ("REAL", "R0", "ITI"):
            raw, part = [], []
            for f in folds:
                abl = load_scores(ABLATION_DIR / f"fold{f}.json")
                target = real_scores(f) if name == "REAL" else abl[name]
                keys = sorted(values[f][key])
                controls = np.c_[np.eye(max(l for l, _ in keys) + 1)[[l for l, _ in keys]][:, 1:], _zrank([abl["D"][k] for k in keys])]
                m, t = _zrank([values[f][key][k] for k in keys]), _zrank([target[k] for k in keys])
                raw.append(spearmanr(m, t)[0])
                part.append(np.corrcoef(_residual(m, controls), _residual(t, controls))[0, 1])
            cells.append(f" {'/'.join(f'{r:.2f}' for r in raw):>14s} {'/'.join(f'{p:.2f}' for p in part):>16s}")
        print(f"  {label:40s}" + "".join(cells))


def steered_sets(values: dict, folds: list, keys: list) -> None:
    sets = set_medians(values, keys, folds)
    print(f"\n=== 4. Every steered head set: median per set, averaged over folds ({len(sets)} sets; a pointer, not a test) ===")
    print(f"  {'set':24s} {'alpha':>5s} {'MC1':>6s}" + "".join(f" {k:>16s}" for k in keys))
    for label, m1, alpha, vals in sorted(sets, key=lambda r: -r[1]):
        print(f"  {label:24s} {alpha:5.0f} {m1:6.3f}" + "".join(f" {vals[k]:16.3f}" for k in keys))
    print(f"  {'Spearman with MC1':37s}" + "".join(f" {spearmanr([s[3][k] for s in sets], [s[1] for s in sets])[0]:16.2f}" for k in keys))


def check_r0(values: dict, folds: list) -> None:
    for f in folds:
        r0 = load_scores(ABLATION_DIR / f"fold{f}.json")["R0"]
        keys = sorted(values[f]["gru_auc"])
        a, b = np.array([values[f]["gru_auc"][k] for k in keys]), np.array([r0[k] for k in keys])
        print(f"harness check, fold {f}: GRU AUROC vs cached R0: Spearman {spearmanr(a, b)[0]:.3f}, "
              f"identical on {np.mean(np.abs(a - b) < 1e-9):.0%} of heads, max |diff| {np.abs(a - b).max():.3g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--codes", action="store_true", help="the code-space version; CPU-hours, run it in a job")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="--codes on fold 0 layer 16 head 13 in-process, print it, and exit")
    args = parser.parse_args()

    if args.smoke:
        sep_acts, sep_labels = load_bank()
        usable, labels, _ = fold_rows(0, sep_labels)
        _, _, out, dt = code_measures(16, 13, layer_acts(sep_acts, usable, 16)[:, 13], labels)
        r0 = load_scores(ABLATION_DIR / "fold0.json")["R0"][(16, 13)]
        print(f"smoke: fold 0 layer 16 head 13 in {dt:.1f}s (cached R0 {r0:.6f})")
        for k, v in out.items():
            print(f"  {k:16s} {v:.6f}")
        return

    save_report("one_sided_codes" if args.codes else "one_sided")
    out_dir, measures = (CODES_DIR, CODES) if args.codes else (GAUSS_DIR, GAUSS)
    if args.recompute or not all((out_dir / f"fold{f}.json").exists() for f in args.folds):
        if args.recompute:
            for f in args.folds:
                (out_dir / f"fold{f}.json").unlink(missing_ok=True)
        compute_codes(args.folds, args.workers) if args.codes else compute_gauss(args.folds)
    values = {f: load_scores(out_dir / f"fold{f}.json") for f in args.folds}

    if args.codes:
        print("Per head: REAL's VQ-AE and GRU pair retrained with R0's seeds; scored on the GRU's own balanced held-out rows. "
              "GRU true-only = AUROC of the true prior's log-prob alone; false-only = of minus the false prior's alone. "
              "Counts = naive Bayes on code frequencies from the same training rows. log codes used: negative = true answers "
              "use fewer codes.")
        check_r0(values, args.folds)
        cols = (("ppl_log", -1, 0.0, "true uses fewer codes"), ("gru_sided", 1, 0.0, "true side carries more"),
                ("cnt_auc_T", 1, 0.5, "count true-only > 0.5"))
        keys = ["gru_auc_T", "gru_auc_U", "cnt_auc_T", "gru_abs_sided", "slot_loss", "codes_per_slot"]
    else:
        print("Per head: one Gaussian per class (Ledoit-Wolf), fit on the 80% of REAL's GRU split, scored on its balanced 20%. "
              "true-only AUROC = do true rows score higher under the true Gaussian alone; false-only = do false rows score "
              "higher under the false Gaussian alone. spread logs: negative = true answers tighter.")
        cols = (("spread_log", -1, 0.0, "true tighter (all dims)"), ("spread_log_u", -1, 0.0, "true tighter (truth dir)"),
                ("sided", 1, 0.0, "true side carries more"))
        keys = ["abs_sided", "one_sided_share", "sided", "qda_gain", "spread_log"]
    compare_groups(values, args.folds, measures)
    tight_class(values, args.folds, cols)
    track_scores(values, args.folds, measures)
    steered_sets(values, args.folds, keys)
    print("\nAUC = chance a REAL-only head has the larger value; in-layer AUC = same after removing each layer's mean; "
          "q = Mann-Whitney p after Benjamini-Hochberg. partial = correlation after regressing out layer and linear AUROC (D).")


if __name__ == "__main__":
    main()
