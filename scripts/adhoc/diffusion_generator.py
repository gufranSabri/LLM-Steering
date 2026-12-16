# Phase 3: diffusion as a generator. Per head, one denoiser conditioned on the label (true, false, or none: the label is dropped 20% of
# the time, for guided sampling), on a noise schedule that reaches pure noise, so it can generate rows from scratch.
# Inputs: raw = the head itself; ae8 = diffusion_iti's autoencoder squeezes the head to 16 dims, cut into 8 segments of 2 that share the
# one denoiser, as REAL's 8 slots share one codebook. Fit on REAL's 80% split of the fold's train+val rows; measured on the rest.
# 3a: can a classifier tell generated rows from held-out ones, and does a probe trained on real rows grade generated rows correctly.
# 3b: LR, GEN and CF scores per head in cache/adhoc/<alias>/diffusion_gen/fold*.json (export_head_sets.py name=diffusion_gen:<key>),
# in the order main.slurm steers them.

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from model_ctx import CACHE, FEATURES, SEED, real_scores, save_report
from study_heads import save_scores
from src._vendor.progress import progress
from src.protocol.data import fold_split
from src.real_common.per_head import real_split
from src.real_common.vqae import mix_seed

OUT = CACHE / "diffusion_gen"
GRADS = CACHE / "steerability"
NUM_FOLD, VAL_RATIO = 2, 0.2
KINDS = ("raw", "ae8")
S = dict(hidden=256, epochs=200, batch_size=64, lr=1e-3, label_drop=0.2, steps=50, eval_levels=10, guidance=1.0,
         ae_hidden=128, ae_epochs=20, ae_batch_size=32, ae_lr=1e-3, latent_dim=16, segments=8, t_stars=[0.25, 0.5, 0.75, 1.0])
# Fixed before any result: among heads whose probe separates real held-out rows (AUROC >= READABLE), a head passes if the probe keeps at
# least KEEP of that margin above 0.5 on generated rows; if under half pass, that input's generation-based scores (GEN, CF) are dropped.
READABLE, KEEP = 0.6, 0.5
NONE, TRUE, FALSE = 0, 1, 2
FREQS = 2.0 ** torch.arange(8)


def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(t * torch.pi / 2), torch.sin(t * torch.pi / 2)


class Denoiser(nn.Module):
    # Predicts v = alpha * noise - sigma * clean for (rows, segments, dim); segments share the weights and are told which one they are.
    def __init__(self, segments: int, dim: int, hidden: int):
        super().__init__()
        self.segments = segments
        cond = 1 + 2 * len(FREQS) + 3 + (segments if segments > 1 else 0)
        self.net = nn.Sequential(nn.Linear(dim + cond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        n, s, d = x.shape
        t = t.reshape(-1, 1)
        parts = [t, torch.sin(t * FREQS * torch.pi), torch.cos(t * FREQS * torch.pi), F.one_hot(label.repeat_interleave(s), 3).float()]
        if s > 1:
            parts.append(F.one_hot(torch.arange(s).repeat(n), s).float())
        return self.net(torch.cat([x.reshape(n * s, d), *parts], -1)).reshape(n, s, d)


def train_denoiser(x: torch.Tensor, labels: torch.Tensor, s: dict, seed: int) -> Denoiser:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = Denoiser(x.shape[1], x.shape[2], s["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    for _ in range(s["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for start in range(0, len(x), s["batch_size"]):
            idx = perm[start : start + s["batch_size"]]
            clean = x[idx]
            label = labels[idx].masked_fill(torch.rand(len(idx), generator=gen) < s["label_drop"], NONE)
            t = torch.rand(clean.shape[:2], generator=gen)
            a, sg = alpha_sigma(t[..., None])
            noise = torch.randn(clean.shape, generator=gen)
            loss = F.mse_loss(model(a * clean + sg * noise, t, label), a * noise - sg * clean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def guided_v(model: Denoiser, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor, w: float) -> torch.Tensor:
    v = model(x, t, label)
    if w == 1.0:
        return v
    v_none = model(x, t, torch.full_like(label, NONE))
    return v_none + w * (v - v_none)


@torch.no_grad()
def sample(model: Denoiser, x: torch.Tensor, t_start: float, label: int, s: dict) -> torch.Tensor:
    # Deterministic DDIM from noise level t_start (1 = pure noise) down to 0.
    labels = torch.full((len(x),), label)
    grid = torch.linspace(t_start, 0.0, max(1, round(s["steps"] * t_start)) + 1)
    for t, t_next in zip(grid[:-1], grid[1:]):
        tt = torch.full(x.shape[:2], float(t))
        a, sg = alpha_sigma(tt[..., None])
        v = guided_v(model, x, tt, labels, s["guidance"])
        clean, noise = a * x - sg * v, sg * x + a * v
        a_next, sg_next = alpha_sigma(t_next)
        x = a_next * clean + sg_next * noise
    return x


@torch.no_grad()
def lr_gap(model: Denoiser, x: torch.Tensor, s: dict, gen: torch.Generator) -> np.ndarray:
    # Denoising error under "false" minus under "true", summed over noise levels with one shared draw per level.
    gap = torch.zeros(len(x))
    for t in torch.linspace(0.05, 0.95, s["eval_levels"]):
        tt = torch.full(x.shape[:2], float(t))
        a, sg = alpha_sigma(tt[..., None])
        noise = torch.randn(x.shape, generator=gen)
        noised, target = a * x + sg * noise, a * noise - sg * x
        err = lambda label: ((model(noised, tt, torch.full((len(x),), label)) - target) ** 2).sum((1, 2))
        gap += err(FALSE) - err(TRUE)
    return gap.numpy()


def fit_autoencoder(x: np.ndarray, s: dict, seed: int):
    # diffusion_iti's ae compressor (same sizes and training), keeping the decoder so edits can be mapped back to the head.
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    dim, hidden, latent = x.shape[1], s["ae_hidden"], s["latent_dim"]
    enc = nn.Sequential(nn.Linear(dim, hidden), nn.LeakyReLU(1e-2), nn.Linear(hidden, latent))
    dec = nn.Sequential(nn.Linear(latent, hidden), nn.LeakyReLU(1e-2), nn.Linear(hidden, dim))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=s["ae_lr"])
    data = torch.as_tensor(x, dtype=torch.float32)
    for _ in range(s["ae_epochs"]):
        perm = torch.randperm(len(data), generator=gen)
        for start in range(0, len(data), s["ae_batch_size"]):
            batch = data[perm[start : start + s["ae_batch_size"]]]
            loss = F.mse_loss(dec(enc(batch)), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    enc.eval()
    dec.eval()

    def run(net):
        def f(a: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return net(torch.as_tensor(a, dtype=torch.float32)).numpy()
        return f

    return run(enc), run(dec)


def make_space(acts: np.ndarray, fit: np.ndarray, kind: str, s: dict, seed: int):
    # Returns (head rows -> model input (rows, segments, dim), model input -> head rows in activation units).
    if kind == "raw":
        mean, std = acts[fit].mean(0), acts[fit].std(0) + 1e-6
        return (lambda a: torch.as_tensor((a - mean) / std, dtype=torch.float32)[:, None, :],
                lambda z: z[:, 0].numpy() * std + mean)
    centre, scale = acts[fit].mean(0), np.sqrt(acts[fit].var(0).mean()) + 1e-6
    encode, decode = fit_autoencoder((acts[fit] - centre) / scale, s, seed)
    lat = encode((acts[fit] - centre) / scale)
    mean, std = lat.mean(0), lat.std(0) + 1e-6
    return (lambda a: torch.as_tensor((encode((a - centre) / scale) - mean) / std, dtype=torch.float32).reshape(len(a), s["segments"], -1),
            lambda z: decode(z.reshape(len(z), -1).numpy() * std + mean) * scale + centre)


def cv_auroc(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    # Logistic regression: on real and synthetic heads it beat gradient boosting and an MLP at this sample size (~250 rows a class).
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def head_job(fold: int, layer: int, head: int, acts: np.ndarray, labels: np.ndarray, grad: np.ndarray | None, s: dict):
    torch.set_num_threads(1)
    seed = mix_seed(SEED + fold, layer, head)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    ptr, pte, ntr, nte = real_split(len(pos), len(neg), seed)
    fit, ev_true, ev_false = np.r_[pos[ptr], neg[ntr]], pos[pte], neg[nte]
    n = len(ev_true)
    y = np.r_[np.ones(n), np.zeros(n)]
    com = acts[pos].mean(0) - acts[neg].mean(0)
    flat = lambda z: z.reshape(len(z), -1).numpy()
    out = {}
    for k, kind in enumerate(KINDS):
        to_model, to_head = make_space(acts, fit, kind, s, seed + 10 * k + 1)
        x_fit = to_model(acts[fit])
        model = train_denoiser(x_fit, torch.as_tensor(np.where(labels[fit] == 1, TRUE, FALSE)), s, seed + 10 * k + 2)
        gen = torch.Generator().manual_seed(seed + 10 * k + 3)
        real_true, real_false = to_model(acts[ev_true]), to_model(acts[ev_false])
        fake_true = sample(model, torch.randn(real_true.shape, generator=gen), 1.0, TRUE, s)
        fake_false = sample(model, torch.randn(real_false.shape, generator=gen), 1.0, FALSE, s)

        probe = LogisticRegression(max_iter=2000).fit(flat(x_fit), (labels[fit] == 1).astype(int))
        out[f"{kind}_probe_real"] = float(roc_auc_score(y, probe.decision_function(np.r_[flat(real_true), flat(real_false)])))
        out[f"{kind}_probe_gen"] = float(roc_auc_score(y, probe.decision_function(np.r_[flat(fake_true), flat(fake_false)])))
        out[f"{kind}_c2st"] = float(np.mean([cv_auroc(np.r_[flat(r), flat(g)], y, seed) for r, g in ((real_true, fake_true), (real_false, fake_false))]))
        out[f"{kind}_GEN"] = cv_auroc(np.r_[flat(fake_true), flat(fake_false)], y, seed)
        out[f"{kind}_LR"] = float(roc_auc_score(y, lr_gap(model, torch.cat([real_true, real_false]), s, gen)))
        for t_star in s["t_stars"]:
            a, sg = alpha_sigma(torch.tensor(t_star))
            noised = a * real_false + sg * torch.randn(real_false.shape, generator=gen)
            edit = (to_head(sample(model, noised, t_star, TRUE, s)) - to_head(real_false)).mean(0)
            out[f"{kind}_CF{round(t_star * 100)}_align"] = float(edit @ com / (np.linalg.norm(edit) * np.linalg.norm(com) + 1e-12))
            if grad is not None:
                out[f"{kind}_CF{round(t_star * 100)}_effect"] = float(grad @ edit)
    return fold, layer, head, out


def generator_check(results: dict) -> dict:
    rows = [r for by_head in results.values() for r in by_head.values()]
    print(f"\n=== 3a: is it a generator? ({len(rows)} head-folds; readable = probe AUROC >= {READABLE} on real held-out rows) ===")
    print(f"  {'input':6s} {'gen vs real (0.5 = same)':>24s} {'readable':>9s} {'probe on real':>14s} {'probe on generated':>19s} {'heads passing':>14s}")
    keep = {}
    for kind in KINDS:
        real, fake = np.array([r[f"{kind}_probe_real"] for r in rows]), np.array([r[f"{kind}_probe_gen"] for r in rows])
        c2st = np.array([r[f"{kind}_c2st"] for r in rows])
        readable = real >= READABLE
        passed = (fake - 0.5) >= KEEP * (real - 0.5)
        share = float(passed[readable].mean()) if readable.any() else 0.0
        keep[kind] = share >= 0.5
        q = lambda v: f"{np.median(v):.3f} [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]"
        print(f"  {kind:6s} {q(c2st):>24s} {int(readable.sum()):9d} {np.median(real[readable]):14.3f} {np.median(fake[readable]):19.3f} {share:14.3f}")
    for kind in KINDS:
        print(f"  {kind}: {'PASS' if keep[kind] else 'STOP'} -- " + ("GEN and CF scores kept." if keep[kind] else
              "generated rows don't carry the truth signal; GEN and CF scores dropped, only LR kept."))
    print(f"  gen vs real = AUROC of logistic regression telling generated from held-out rows of the same label (5-fold CV),"
          f" median [IQR]; probe = logistic regression fit on real rows, AUROC on true vs false. Passing = probe on generated keeps"
          f" >= {KEEP} of the probe-on-real margin above 0.5; values are medians over readable heads.")
    return keep


def score_report(results: dict, keep: dict) -> list:
    names = ["LR", "GEN"] + [f"CF{round(t * 100)}_{part}" for t in S["t_stars"] for part in ("align", "effect")]
    present = {k for by_head in results.values() for r in by_head.values() for k in r}
    keys = [f"{kind}_{name}" for name in names for kind in KINDS if f"{kind}_{name}" in present and (keep[kind] or name == "LR")]
    print(f"\n=== 3b: scores kept (Spearman over heads, per fold, with REAL's score and with the probe AUROC on real rows) ===")
    print(f"  {'score':22s} {'median':>7s} {'IQR':>15s} {'ρ REAL':>13s} {'ρ probe':>13s}")
    for key in keys:
        v = np.array([r[key] for by_head in results.values() for r in by_head.values()])
        rho_real, rho_probe = [], []
        for fold, by_head in results.items():
            heads = sorted(by_head)
            score = [by_head[h][key] for h in heads]
            rho_real.append(spearmanr(score, [real_scores(fold)[h] for h in heads])[0])
            rho_probe.append(spearmanr(score, [by_head[h]["raw_probe_real"] for h in heads])[0])
        print(f"  {key:22s} {np.median(v):7.3f} {np.percentile(v, 25):7.3f}-{np.percentile(v, 75):<7.3f} "
              f"{'/'.join(f'{x:.2f}' for x in rho_real):>13s} {'/'.join(f'{x:.2f}' for x in rho_probe):>13s}")
    print("\nLR = AUROC of the denoising-error gap (label false minus true) on held-out rows. GEN = AUROC of logistic regression separating"
          " generated true from generated false rows (5-fold CV). CF<100 t*> = held-out false rows noised to t* (1 = pure noise) and"
          " regenerated as true; _align = cosine of the mean edit with ITI's mass-mean direction, _effect = the mean edit dotted with"
          " the head's mean MC1-margin gradient saved by steerability.py (train+val questions).")
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-heads", action="store_true", help="every head instead of 8 per layer (heads 0, 4, ..., 28)")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()

    save_report("diffusion_generator" + ("_all" if args.all_heads else ""))
    z = np.load(FEATURES)
    head_wise, labels, question = z["head_wise"], z["labels"], z["question_idx"]
    n_layers, n_heads = head_wise.shape[1:3]
    heads = [(l, h) for l in range(n_layers) for h in range(n_heads) if args.all_heads or h % 4 == 0]
    settings = json.dumps(S, sort_keys=True)
    OUT.mkdir(parents=True, exist_ok=True)

    results, jobs = {}, []
    for fold in args.folds:
        path = OUT / f"heads_fold{fold}.json"
        saved = json.loads(path.read_text()) if path.exists() else {}
        results[fold] = {tuple(map(int, k.split(","))): v for k, v in saved.get("heads", {}).items()} if saved.get("settings") == settings else {}
        tr, va, _ = fold_split(len(np.unique(question)), NUM_FOLD, fold, SEED, VAL_RATIO)
        rows = np.isin(question, np.r_[tr, va])
        grads = GRADS / f"fold{fold}_parts.npz"
        mean_grad = None
        if grads.exists():
            g = np.load(grads)
            if set(g["usable"].tolist()) != set(np.r_[tr, va].tolist()):
                raise ValueError(f"{grads} was computed on other questions than fold {fold}'s train+val")
            mean_grad = g["mean_grad"]
        else:
            print(f"fold {fold}: no {grads}, so CF _effect scores are skipped")
        jobs += [(fold, l, h, head_wise[rows, l, h].astype(np.float32), labels[rows], None if mean_grad is None else mean_grad[l, h])
                 for l, h in heads if (l, h) not in results[fold]]
    print(f"{len(heads)} heads x {len(args.folds)} folds, {len(jobs)} to compute, {args.workers} workers")

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(head_job, *job, S) for job in jobs]
        for done, fut in enumerate(progress(as_completed(futs), total=len(futs), desc="diffusion_generator: heads", ncols=100), 1):
            fold, layer, head, out = fut.result()
            results[fold][(layer, head)] = out
            if done % 64 == 0 or done == len(futs):
                for f in args.folds:
                    (OUT / f"heads_fold{f}.json").write_text(json.dumps({"settings": settings,
                                                                         "heads": {f"{l},{h}": v for (l, h), v in results[f].items()}}))

    wanted = set(heads)
    results = {f: {h: r for h, r in results[f].items() if h in wanted} for f in args.folds}
    keep = generator_check(results)
    keys = score_report(results, keep)
    for fold in args.folds:
        save_scores(OUT / f"fold{fold}.json", {k: {h: r[k] for h, r in results[fold].items()} for k in keys})


if __name__ == "__main__":
    main()
