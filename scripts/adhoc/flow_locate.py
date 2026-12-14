# Flow-matching LOCATE (CPU): per head a conditional flow over {truthful, untruthful}; --centre keeps only shape differences.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from model_ctx import CACHE, mc1, real_scores, save_report
from real_ablations import (FEATURES, ITI_RUN, N_Q, REAL_RUN, SEED, TOP_K, _real_split, actual_heads, fold_rows, iti_top_k,
                            layer_acts, layer_r2, spread, top_k)
from src._vendor.progress import progress
from src.protocol.data import separate_by_question
from src.real_common.vqae import compute_metrics, mix_seed

ABLATION_DIR = CACHE / "real_ablation"
SHAPE_DIR = CACHE / "head_props"
HIDDEN, STEPS, BATCH, LR = 256, 1500, 128, 1e-3
EVAL_T = (0.1, 0.3, 0.5, 0.7, 0.9)


class Velocity(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 3, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t, c):
        return self.net(torch.cat([x, t, F.one_hot(c, 2).float()], dim=-1))


def train_flow(pos: torch.Tensor, neg: torch.Tensor, seed: int) -> Velocity:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = Velocity(pos.shape[1], HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    half = BATCH // 2
    c = torch.cat([torch.ones(half, dtype=torch.long), torch.zeros(half, dtype=torch.long)])
    for _ in range(STEPS):
        # Balanced batches, so both conditions are learned from the same number of samples.
        x1 = torch.cat([pos[torch.randint(len(pos), (half,), generator=gen)], neg[torch.randint(len(neg), (half,), generator=gen)]])
        x0 = torch.randn(x1.shape, generator=gen)
        t = torch.rand(BATCH, 1, generator=gen)
        loss = F.mse_loss(model((1 - t) * x0 + t * x1, t, c), x1 - x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


def score_head(layer: int, head: int, acts: np.ndarray, labels: np.ndarray, seed: int, centre: bool):
    torch.set_num_threads(1)
    t0 = time.time()
    job_seed = mix_seed(seed, layer, head)
    x = torch.as_tensor(acts, dtype=torch.float32)
    y = torch.as_tensor(labels)
    pos_all, neg_all = x[y == 1], x[y == 0]
    ptr, pte, ntr, nte = _real_split(len(pos_all), len(neg_all), job_seed + 31)

    train = torch.cat([pos_all[ptr], neg_all[ntr]])
    mean, std = train.mean(0), train.std(0) + 1e-6
    pos_tr, neg_tr = (pos_all[ptr] - mean) / std, (neg_all[ntr] - mean) / std
    pos_te, neg_te = (pos_all[pte] - mean) / std, (neg_all[nte] - mean) / std
    if centre:
        # Test rows are centred on their own class's training mean; uses the label, which is fine for ranking heads.
        mu_pos, mu_neg = pos_tr.mean(0), neg_tr.mean(0)
        pos_tr, pos_te, neg_tr, neg_te = pos_tr - mu_pos, pos_te - mu_pos, neg_tr - mu_neg, neg_te - mu_neg
    test = torch.cat([pos_te, neg_te])
    y_test = np.r_[np.ones(len(pte)), np.zeros(len(nte))]

    model = train_flow(pos_tr, neg_tr, job_seed + 21).eval()
    gen = torch.Generator().manual_seed(job_seed + 41)
    ones, zeros = torch.ones(len(test), dtype=torch.long), torch.zeros(len(test), dtype=torch.long)
    disagree, loss_t, loss_u = torch.zeros(len(test)), torch.zeros(len(test)), torch.zeros(len(test))
    with torch.no_grad():
        for t in EVAL_T:
            x0 = torch.randn(test.shape, generator=gen)
            xt, tt = (1 - t) * x0 + t * test, torch.full((len(test), 1), t)
            v_true, v_false = model(xt, tt, ones), model(xt, tt, zeros)
            disagree += ((v_true - v_false) ** 2).mean(-1)
            loss_t += ((v_true - (test - x0)) ** 2).mean(-1)
            loss_u += ((v_false - (test - x0)) ** 2).mean(-1)
    out = {
        "FM_disagree": float(disagree.mean() / len(EVAL_T)),
        "FM_auroc": float(compute_metrics(y_test, (loss_u - loss_t).numpy())[1]),
    }
    return layer, head, out, time.time() - t0


def out_dir(centre: bool) -> Path:
    return CACHE / ("flow_locate_centred" if centre else "flow_locate")


def compute_fold(fold: int, sep_acts: list, sep_labels: list, workers: int, centre: bool) -> dict:
    path = out_dir(centre) / f"fold{fold}.json"
    if path.exists():
        print(f"fold {fold}: loading saved scores from {path}")
        raw = json.loads(path.read_text())
        return {v: {tuple(map(int, k.split(","))): s for k, s in d.items()} for v, d in raw.items()}

    usable, labels, _ = fold_rows(fold, sep_labels)
    n_layers, n_heads = sep_acts[0].shape[1], sep_acts[0].shape[2]
    layers = {l: layer_acts(sep_acts, usable, l) for l in range(n_layers)}
    scores: dict = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(score_head, l, h, layers[l][:, h, :], labels, SEED, centre) for l in range(n_layers) for h in range(n_heads)]
        mode = "centred flow" if centre else "flow"
        bar = progress(None, total=len(futs), desc=f"fold {fold}: {mode} (heads, {workers} workers)", ncols=100)
        for fut in as_completed(futs):
            l, h, out, _ = fut.result()
            for variant, s in out.items():
                scores.setdefault(variant, {})[(l, h)] = s
            bar.update(1)
        bar.close()
    print(f"fold {fold}: scored {n_layers * n_heads} heads in {time.time() - t0:.0f}s")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({v: {f"{l},{h}": s for (l, h), s in d.items()} for v, d in scores.items()}))
    return scores


def _load_scores(path: Path) -> dict:
    return {v: {tuple(map(int, k.split(","))): s for k, s in d.items()} for v, d in json.loads(path.read_text()).items()}


def report(fold: int, flow: dict, n_layers: int, n_heads: int, centre: bool) -> None:
    keys = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    ablation = _load_scores(ABLATION_DIR / f"fold{fold}.json")
    shape = _load_scores(SHAPE_DIR / f"fold{fold}.json")["shape"]
    scores = {"REAL": real_scores(fold), "ITI": ablation["ITI"], "R0": ablation["R0"], "shape": shape, **flow}
    real_act, iti_act, shape_top = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold), top_k(shape)
    vec = {v: np.array([d[k] for k in keys]) for v, d in scores.items()}

    rng = np.random.default_rng(0)
    draws = [{keys[i] for i in rng.choice(len(keys), TOP_K, replace=False)} for _ in range(2000)]
    rand = np.array([[*spread(d, n_layers), len(d & real_act), len(d & iti_act), len(d & shape_top)] for d in draws]).mean(0)

    mode = "flow, centred" if centre else "flow"
    rows = (("REAL", f"REAL as steered ({mc1('real_iti')})"), ("ITI", f"ITI probe accuracy ({mc1('iti')})"),
            ("random", "random 48 heads (expected)"), ("R0", f"REAL rerun on CPU ({mc1('real_iti_r0')})"),
            ("shape", f"shape difference ({mc1('real_iti_shape')})"),
            ("FM_disagree", f"{mode}: condition disagreement"), ("FM_auroc", f"{mode}: loss-ratio AUROC"))
    print(f"\n=== fold {fold}: top-{TOP_K} of {len(keys)} heads ===")
    print(f"{'variant':34s} {'layers':>6s} {'max/L':>6s} {'∩REAL':>6s} {'∩ITI':>6s} {'∩shape':>7s} "
          f"{'ρ REAL':>7s} {'ρ ITI':>6s} {'ρ shape':>8s} {'layerR²':>8s} {'median':>7s}")
    for name, label in rows:
        if name == "random":
            print(f"{label:34s} {rand[0]:6.1f} {rand[1]:6.1f} {rand[2]:6.1f} {rand[3]:6.1f} {rand[4]:7.1f}")
            continue
        top = iti_top_k(scores[name], n_layers, n_heads) if name == "ITI" else top_k(scores[name])
        n_l, max_l = spread(top, n_layers)
        rho = [spearmanr(vec[name], vec[ref])[0] for ref in ("REAL", "ITI", "shape")]
        print(f"{label:34s} {n_l:6d} {max_l:6d} {len(top & real_act):6d} {len(top & iti_act):6d} {len(top & shape_top):7d} "
              f"{rho[0]:7.2f} {rho[1]:6.2f} {rho[2]:8.2f} {layer_r2(scores[name], n_layers, n_heads):8.2f} {np.median(vec[name]):7.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--centre", action="store_true", help="centre each class on its own mean, so only shape differences count")
    parser.add_argument("--smoke", action="store_true", help="score one head in-process, print it, and exit")
    args = parser.parse_args()

    if not args.smoke:
        save_report("flow_locate_centred" if args.centre else "flow_locate")
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    n_layers, n_heads = sep_acts[0].shape[1], sep_acts[0].shape[2]

    if args.smoke:
        usable, labels, _ = fold_rows(0, sep_labels)
        _, _, out, dt = score_head(16, 13, layer_acts(sep_acts, usable, 16)[:, 13, :], labels, SEED, args.centre)
        print(f"smoke: fold 0 layer 16 head 13 -> {out} in {dt:.1f}s")
        return

    for fold in args.folds:
        report(fold, compute_fold(fold, sep_acts, sep_labels, args.workers, args.centre), n_layers, n_heads, args.centre)
    print("\n∩ = heads shared with that method's top-48 (REAL/ITI: the heads actually steered). ρ = Spearman over all heads. "
          "layerR² = share of score variance explained by layer alone. disagreement median is in squared standardized units.")


if __name__ == "__main__":
    main()
