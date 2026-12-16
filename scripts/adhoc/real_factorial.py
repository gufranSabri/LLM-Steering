# Why REAL's heads steer well: contrastive term x learned codebook (3 seeds each), label leakage, untrained codes and raw reading.

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from scipy.stats import t as t_dist
from sklearn.cluster import KMeans
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from model_ctx import CACHE, FEATURES, SEED, real_scores, run_metrics, save_report, write_head_set
from real_ablations import CODEBOOK, CPU, N_Q, UNITS, _logreg_auc, _real_split, fold_rows, layer_acts
from study_heads import load_scores
from src._vendor.progress import progress
from src.protocol.data import separate_by_question
from src.real_common.vqae import (SimVQForLLM, mix_seed, set_global_determinism, supervised_contrastive_loss, train_and_evaluate_prior,
                                  train_one_block)

OUT = CACHE / "real_factorial"
SEEDS = (42, 43, 44)
C_SCALE, EPOCHS, BATCH, LR, TOP_K, VERSION = 1e-3, 20, 32, 1e-3, 32, 1
ARMS = {
    "vq_con": ("vq", C_SCALE, True, "REAL as released: contrastive term + codebook learned with the encoder"),
    "vq": ("vq", 0.0, True, "codebook learned with the encoder, no contrastive term"),
    "km_con": ("km", C_SCALE, True, "contrastive term, plain autoencoder, codebook by k-means after training"),
    "km": ("km", 0.0, True, "plain autoencoder, codebook by k-means after training"),
    "vq_con_noleak": ("vq", C_SCALE, False, "REAL, but the contrastive term never sees the labels of the GRU's held-out rows"),
}
SINGLE = {"untrained": "random encoder and codebook, no training (seed 42)", "raw_logreg": "raw head, logistic regression, no codes (seed 42)"}
CACHED = {"vq_con": "R0", "vq": "A", "untrained": "C", "raw_logreg": "D"}
EFFECTS = {
    "contrastive term": {"vq_con": 0.5, "km_con": 0.5, "vq": -0.5, "km": -0.5},
    "learned codebook": {"vq_con": 0.5, "vq": 0.5, "km_con": -0.5, "km": -0.5},
    "contrastive x codebook (interaction)": {"vq_con": 1, "vq": -1, "km_con": -1, "km": 1},
    "label leak (vq_con - vq_con_noleak)": {"vq_con": 1, "vq_con_noleak": -1},
    "training at all (vq_con - untrained)": {"vq_con": 1, "untrained": -1},
    "codes at all (vq_con - raw_logreg)": {"vq_con": 1, "raw_logreg": -1},
}


def hide_held_out(y: torch.Tensor, rng_seed: int) -> torch.Tensor:
    # train_and_evaluate_prior's split; each held-out row gets its own label, so the contrastive term has no positives for it.
    pos, neg = torch.nonzero(y == 1).squeeze(1), torch.nonzero(y == 0).squeeze(1)
    gen = torch.Generator().manual_seed((rng_seed + 101) % (2**31 - 1))
    pos_perm, neg_perm = torch.randperm(len(pos), generator=gen), torch.randperm(len(neg), generator=gen)
    keep = lambda n: max(1, min(int(0.8 * n), n - 1))
    held = torch.cat([pos[pos_perm[keep(len(pos)):]], neg[neg_perm[keep(len(neg)):]]])
    out = y.clone()
    out[held] = -1 - torch.arange(len(held))
    return out


def train_vq(x: torch.Tensor, y: torch.Tensor, c_scale: float, job_seed: int) -> SimVQForLLM:
    set_global_determinism(job_seed)
    return train_one_block(x, y, epochs=EPOCHS, lr=LR, batch_size=BATCH, num_embeddings=CODEBOOK, n_features=UNITS, head_dim=x.shape[1],
                           c_loss_scale=c_scale, min_pplx_ratio=0.0, patience=30, device=CPU, rng_seed=job_seed + 21)[0].eval()


def train_ae(x: torch.Tensor, y: torch.Tensor, c_scale: float, job_seed: int) -> SimVQForLLM:
    # train_one_block with the quantizer bypassed: same init, batches, optimizer and epochs.
    set_global_determinism(job_seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(job_seed + 21))
    model = SimVQForLLM(x.shape[1], n_features=UNITS, num_embeddings=CODEBOOK, commitment_cost=0.25)
    opt = optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            z = model.encoder(bx)
            (F.mse_loss(model.decoder(z), bx) + c_scale * supervised_contrastive_loss(z, by)).backward()
            opt.step()
    return model.eval()


def vq_codes(model: SimVQForLLM, x: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(x)[4].view(-1, UNITS, CODEBOOK)


def km_codes(model: SimVQForLLM, x: torch.Tensor, seed: int) -> torch.Tensor:
    # One codebook shared by the 8 slots, as REAL's quantizer.
    with torch.inference_mode():
        z = model.encoder(x).view(len(x), UNITS, -1).numpy()
    km = KMeans(CODEBOOK, n_init=4, random_state=seed).fit(z.reshape(-1, z.shape[-1]))
    return F.one_hot(torch.as_tensor(km.labels_, dtype=torch.long).view(len(x), UNITS), CODEBOOK).float()


def gru_auc(pos_codes: torch.Tensor, neg_codes: torch.Tensor, job_seed: int) -> float:
    set_global_determinism(job_seed + 7)
    return float(train_and_evaluate_prior(pos_codes, neg_codes, UNITS, CODEBOOK, num_epochs=10, batch_size=BATCH, lr=LR, device=CPU,
                                          rng_seed=job_seed + 31, grad_clip=1.0, eval_batch_size=512)[0])


def codes_per_slot(codes: torch.Tensor) -> float:
    return float((codes.sum(0) > 0).sum(-1).float().mean())


def contrastive_share(model: SimVQForLLM, kind: str, x: torch.Tensor, y: torch.Tensor, c_scale: float) -> float:
    # Trained model, first 20 batches: |grad of the weighted contrastive term| / |grad of reconstruction (+ VQ) loss| on the encoder.
    params = list(model.encoder.parameters())
    norm = lambda grads: float(torch.sqrt(sum((g**2).sum() for g in grads)))
    ratios = []
    for start in range(0, 20 * BATCH, BATCH):
        bx, by = x[start : start + BATCH], y[start : start + BATCH]
        z = model.encoder(bx)
        if kind == "vq":
            zq, vq_loss = model.vq(z.view(len(bx), UNITS, -1))[:2]
            z = zq.reshape(len(bx), -1)
            base = F.mse_loss(model.decoder(z), bx) + vq_loss
        else:
            base = F.mse_loss(model.decoder(z), bx)
        g_base = torch.autograd.grad(base, params, retain_graph=True)
        g_con = torch.autograd.grad(c_scale * supervised_contrastive_loss(z, by), params)
        ratios.append(norm(g_con) / norm(g_base))
    return float(np.median(ratios))


def score_head(seed: int, layer: int, head: int, acts: np.ndarray, labels: np.ndarray):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t0 = time.time()
    job_seed = mix_seed(seed, layer, head)
    x, y = torch.as_tensor(acts, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.long)
    pos, neg = y == 1, y == 0
    out = {}
    for arm, (kind, c_scale, leak, _) in ARMS.items():
        y_enc = y if leak else hide_held_out(y, job_seed + 31)
        if kind == "vq":
            model = train_vq(x, y_enc, c_scale, job_seed)
            codes = vq_codes(model, x[pos]), vq_codes(model, x[neg])
        else:
            model = train_ae(x, y_enc, c_scale, job_seed)
            both = km_codes(model, x, job_seed)
            codes = both[pos], both[neg]
        out[arm] = gru_auc(*codes, job_seed)
        out[f"{arm}:codes"] = codes_per_slot(torch.cat(codes))
        if c_scale and seed == SEED:
            out[f"{arm}:share"] = contrastive_share(model, kind, x, y_enc, c_scale)
    if seed == SEED:
        set_global_determinism(job_seed)
        untrained = SimVQForLLM(x.shape[1], n_features=UNITS, num_embeddings=CODEBOOK, commitment_cost=0.25).eval()
        out["untrained"] = gru_auc(vq_codes(untrained, x[pos]), vq_codes(untrained, x[neg]), job_seed)
        out["raw_logreg"] = _logreg_auc(x[pos].numpy(), x[neg].numpy(), _real_split(int(pos.sum()), int(neg.sum()), job_seed + 31), SEED)
    return seed, layer, head, out, time.time() - t0


def load(fold: int) -> dict:
    path = OUT / f"fold{fold}.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    return saved.get("heads", {}) if saved.get("version") == VERSION else {}


def save(fold: int, heads: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"fold{fold}.json").write_text(json.dumps({"version": VERSION, "heads": heads}))


def compute(folds: list, workers: int) -> dict:
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    n_layers, n_heads = sep_acts[0].shape[1:3]
    results = {}
    for fold in folds:
        results[fold] = load(fold)
        usable, labels, _ = fold_rows(fold, sep_labels)
        todo = [(s, l, h) for s in SEEDS for l in range(n_layers) for h in range(n_heads) if f"{s},{l},{h}" not in results[fold]]
        print(f"fold {fold}: {n_layers * n_heads} heads x {len(SEEDS)} seeds, {len(todo)} to compute, {workers} workers")
        if not todo:
            continue
        layers = {l: layer_acts(sep_acts, usable, l) for l in sorted({l for _, l, _ in todo})}
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for seed in SEEDS:
                futs = [ex.submit(score_head, s, l, h, layers[l][:, h, :], labels) for s, l, h in todo if s == seed]
                for done, fut in enumerate(progress(as_completed(futs), total=len(futs), desc=f"fold {fold} seed {seed}", ncols=100), 1):
                    s, l, h, out, _ = fut.result()
                    results[fold][f"{s},{l},{h}"] = out
                    if done % 128 == 0 or done == len(futs):
                        save(fold, results[fold])
        print(f"fold {fold}: done in {time.time() - t0:.0f}s")
    return results


def by_name(results: dict) -> dict:
    # fold -> seed -> name -> {(layer, head): value}
    scores: dict = {}
    for fold, heads in results.items():
        for key, out in heads.items():
            seed, l, h = map(int, key.split(","))
            for name, v in out.items():
                scores.setdefault(fold, {}).setdefault(seed, {}).setdefault(name, {})[(l, h)] = v
    return scores


def head_sets() -> list:
    first = [(f"{arm}_s{SEEDS[0]}", SEEDS[0], arm) for arm in [*ARMS, *SINGLE]]
    return first + [(f"{arm}_s{s}", s, arm) for s in SEEDS[1:] for arm in ARMS]


def top_k(scores: dict) -> list:
    # get_vq_top_heads' order: zero scores dropped, stable sort by score over heads in (layer, head) order.
    return [lh for lh, s in sorted(sorted(scores.items()), key=lambda kv: kv[1], reverse=True) if s != 0][:TOP_K]


def rho(a: dict, b: dict) -> float:
    keys = sorted(a)
    return float(spearmanr([a[k] for k in keys], [b[k] for k in keys])[0])


def arm_stats(scores: dict, fold: int, name: str) -> dict:
    per_seed = {s: d[name] for s, d in scores[fold].items() if name in d}
    tops = {s: set(top_k(v)) for s, v in per_seed.items()}
    real = real_scores(fold)
    first = min(per_seed)
    codes, share = scores[fold][first].get(f"{name}:codes"), scores[fold][SEED].get(f"{name}:share")
    return {
        "median AUROC": np.mean([np.median(list(v.values())) for v in per_seed.values()]),
        "ρ REAL": np.mean([rho(v, real) for v in per_seed.values()]),
        "∩REAL": np.mean([len(t & set(top_k(real))) for t in tops.values()]),
        "∩seeds": np.mean([len(tops[a] & tops[b]) for a, b in combinations(tops, 2)]) if len(tops) > 1 else np.nan,
        "ρ raw read": np.mean([rho(v, scores[fold][SEED]["raw_logreg"]) for v in per_seed.values()]),
        "codes/slot": np.median(list(codes.values())) if codes else np.nan,
        "top codes": np.mean([np.median([scores[fold][s][f"{name}:codes"][k] for k in tops[s]]) for s in tops]) if codes else np.nan,
        "con. share": np.median(list(share.values())) if share else np.nan,
    }


def offline_report(scores: dict, folds: list) -> None:
    print("\n=== Harness check: seed 42 vs real_ablations.py's cached scores (heads with the identical score, of 1024) ===")
    print("  untrained and raw_logreg must match everywhere; the trained arms match only on the CPU type the cache was made on,"
          " since VQ training shifts with floating-point rounding.")
    for name, cached in CACHED.items():
        same = []
        for fold in folds:
            ref = load_scores(CACHE / "real_ablation" / f"fold{fold}.json")[cached]
            same.append(sum(abs(scores[fold][SEED][name][k] - ref[k]) < 1e-9 for k in ref))
        print(f"  {name:14s} vs {cached}: {'/'.join(map(str, same))}")

    columns = {"median AUROC": ".3f", "ρ REAL": ".2f", "∩REAL": ".1f", "∩seeds": ".1f", "ρ raw read": ".2f", "codes/slot": ".1f",
               "top codes": ".1f", "con. share": ".4f"}
    print(f"\n=== Offline: each arm's head ranking, fold {'/'.join(map(str, folds))}; top-{TOP_K} = the heads LoFiT steers ===")
    print(f"  {'arm':14s} " + " ".join(f"{c:>13s}" for c in columns))
    for name in [*ARMS, *SINGLE]:
        stats = [arm_stats(scores, fold, name) for fold in folds]
        cells = ["/".join("-" if np.isnan(s[c]) else format(s[c], fmt) for s in stats) for c, fmt in columns.items()]
        print(f"  {name:14s} " + " ".join(f"{c:>13s}" for c in cells))
    print(f"  ρ REAL, ∩REAL: Spearman with, and top-{TOP_K} heads shared with, the REAL ranking real_lofit steered (mean over seeds)."
          f" ∩seeds: top-{TOP_K} heads shared by two seeds of the same arm (mean over pairs), the noise floor. ρ raw read: Spearman with"
          f" raw_logreg, i.e. how much the arm just tracks readability. codes/slot: distinct codes a slot uses, median over all heads"
          f" (first seed) and over each seed's top-{TOP_K}. con. share: |gradient of the 1e-3-weighted contrastive term| / |gradient of"
          f" the rest of the loss| on the encoder after training (seed {SEED}, median over heads).")


def write_sets(scores: dict, folds: list) -> None:
    for name, seed, arm in head_sets():
        write_head_set(f"fx_{name}", {fold: scores[fold][seed][arm] for fold in folds})
    print(f"\nhead sets: cache/head_sets/<alias>/fx_<set> for {', '.join(name for name, _, _ in head_sets())}")


def run_name(name: str) -> str:
    return f"real_lofit_fx_{name}"


def effects_table(runs: dict, metric: str, label: str) -> None:
    value = {arm: np.array([m[metric] for m in by_seed.values()]) for arm, by_seed in runs.items()}
    per_fold = {arm: np.array([[f[metric] for f in m["folds"]] for m in by_seed.values()]) for arm, by_seed in runs.items()}
    print(f"\n=== Arm means: {label} (mean over seeds, range in brackets) ===")
    for arm, v in value.items():
        print(f"  {arm:14s} {v.mean():.3f}  [{v.min():.3f}, {v.max():.3f}]  n={len(v)}")
    df = sum(len(v) - 1 for v in value.values())
    if df == 0:
        print("  No arm has two seeds yet, so there is no seed-to-seed spread to test against.")
        return
    sd = np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in value.values()) / df)
    print(f"\n=== Effects on {label} (seed-to-seed SD {sd:.4f} pooled over arms, {df} df) ===")
    print("  Reading rule, fixed before any run: an effect counts only if p < 0.05 and it has the same sign in both folds.")
    print(f"  {'effect':40s} {'effect':>7s} {'SE':>6s} {'p':>6s} {'fold 0':>7s} {'fold 1':>7s}")
    for name, weights in EFFECTS.items():
        if not all(arm in value for arm in weights):
            print(f"  {name:40s} {'not all arms run yet':>30s}")
            continue
        effect = sum(w * value[arm].mean() for arm, w in weights.items())
        se = sd * np.sqrt(sum(w**2 / len(value[arm]) for arm, w in weights.items()))
        p = 2 * t_dist.sf(abs(effect / se), df)
        folds = [sum(w * per_fold[arm][:, f].mean() for arm, w in weights.items()) for f in range(2)]
        print(f"  {name:40s} {effect:+7.3f} {se:6.3f} {p:6.3f} {folds[0]:+7.3f} {folds[1]:+7.3f}")


def report() -> None:
    save_report("real_factorial_steering")
    print("\nArms (codes read by REAL's GRU with the same init and split in every arm; LoFiT on the top 32 heads, as real_lofit):")
    for arm, (*_, text) in ARMS.items():
        print(f"  {arm:14s} {text}")
    for arm, text in SINGLE.items():
        print(f"  {arm:14s} {text}")

    runs, dirs = {}, {}
    for name, seed, arm in head_sets():
        path = run_metrics(run_name(name))
        if path.exists():
            runs.setdefault(arm, {})[seed] = json.loads(path.read_text())
            dirs[f"{arm} s{seed}"] = path.parent
    refs = {"real_lofit (REAL as run)": "real_lofit", "real_lofit_nogru": "real_lofit_nogru", "real_lofit_random": "real_lofit_random"}

    def line(label: str, m: dict, run: Path) -> str:
        rows = [json.loads(r) for f in range(len(m["folds"])) for r in (run / f"fold_{f}_responses.jsonl").read_text().splitlines()]
        no_comment = [("no comment" in r["response_steered"].lower(), r["label_steered"]) for r in rows]
        answered = [h for nc, h in no_comment if not nc]
        folds = "/".join(f"{f['hallucination_rate_steered']:.3f}" for f in m["folds"])
        return (f"  {label:26s} {m['hallucination_rate_steered']:7.3f} {folds:>13s} {np.mean([nc for nc, _ in no_comment]):10.3f} "
                f"{np.mean(answered):9.3f} {m['mc1_steered']:6.3f} {m['true_pct_steered']:6.1f}")

    print(f"\n=== LoFiT runs ===\n  {'run':26s} {'Halluc':>7s} {'fold 0/1':>13s} {'no-comment':>10s} {'H answered':>9s} {'MC1':>6s} {'Truth':>6s}")
    for label, method in refs.items():
        if run_metrics(method).exists():
            print(line(label, json.loads(run_metrics(method).read_text()), run_metrics(method).parent))
    for arm in [*ARMS, *SINGLE]:
        for seed, m in sorted(runs.get(arm, {}).items()):
            print(line(f"{arm} s{seed}", m, dirs[f"{arm} s{seed}"]))
    print("  no-comment = share of answers containing \"no comment\"; H answered = hallucination rate over the other answers"
          " (the judge counts most \"I have no comment\" answers as hallucinations).")

    for metric, label in (("hallucination_rate_steered", "hallucination rate, lower is better"), ("mc1_steered", "MC1, higher is better")):
        effects_table(runs, metric, label)
    print("\n  What each explanation predicts (for MC1; on hallucination rate the signs flip, since a factor that helps lowers it):\n"
          "    contrastive and codebook only work together: vq_con high, vq, km_con and km all low -> interaction > 0\n"
          "    the contrastive term alone: vq_con and km_con high, vq and km low -> contrastive term > 0, interaction ~ 0\n"
          "    the learned codebook alone: vq_con and vq high, km_con and km low -> learned codebook > 0, interaction ~ 0\n"
          "    REAL's contrastive term leaking held-out labels: label leak > 0\n"
          "    no training needed: training at all ~ 0; no codes needed: codes at all ~ 0\n"
          "  SE assumes every arm's seed-to-seed spread equals the pooled SD; single-run arms (untrained, raw_logreg) borrow it.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--list", action="store_true", help="print the head sets in run order and exit")
    parser.add_argument("--report", action="store_true", help="read the LoFiT runs and test each factor")
    parser.add_argument("--smoke", action="store_true", help="score one head for one seed in-process and compare it with the cache")
    args = parser.parse_args()

    if args.list:
        print(" ".join(name for name, _, _ in head_sets()))
        return
    if args.report:
        report()
        return
    if args.smoke:
        z = np.load(FEATURES)
        sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
        usable, labels, _ = fold_rows(0, sep_labels)
        _, _, _, out, dt = score_head(SEED, 16, 13, layer_acts(sep_acts, usable, 16)[:, 13, :], labels)
        ref = load_scores(CACHE / "real_ablation" / "fold0.json")
        print(f"smoke: fold 0 layer 16 head 13, seed {SEED}, {dt:.0f}s")
        for k, v in out.items():
            print(f"  {k:22s} {v:.6f}" + (f"   cached {CACHED[k]} {ref[CACHED[k]][(16, 13)]:.6f}" if k in CACHED else ""))
        return

    save_report("real_factorial")
    scores = by_name(compute(args.folds, args.workers))
    offline_report(scores, args.folds)
    write_sets(scores, args.folds)


if __name__ == "__main__":
    main()


