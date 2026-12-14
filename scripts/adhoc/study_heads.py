# REAL's steered heads vs ITI's: per-head properties (part 1) and where each head's push lands (part 2). CPU only.

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.stats import kurtosis, mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from model_ctx import BASENAME, CACHE, MODEL_NAME, TUNING, real_scores, run_metrics, save_report
from real_ablations import FEATURES, ITI_RUN, N_Q, NUM_FOLD, REAL_RUN, SEED, VAL_RATIO, actual_heads, fold_rows, layer_acts
from src._vendor.progress import progress
from src.protocol.data import fold_split, separate_by_question
from src.real_common.vqae import GRUPrior, mix_seed, set_global_determinism, train_one_block

ABLATION_DIR = CACHE / "real_ablation"
OUT_DIR = CACHE / "head_study"
MODEL_REPO = "models--" + MODEL_NAME.replace("/", "--")
ALPHA = 15.0
ENERGY_SAMPLES = 500
WRITE_SAMPLES = 500
TOP_PCS = 8
UNITS, CODEBOOK = 8, 32
CPU = torch.device("cpu")

# key -> (label, method); the run is runs/<method>_<run tag>.
STEERED = {
    "real": ("REAL", "real_iti"),
    "released": ("REAL released ranking", "real_iti_released"),
    "r0": ("REAL retrained (R0)", "real_iti_r0"),
    "ar": ("paper's GRU (AR)", "real_iti_ar"),
    "shape": ("shape ranking", "real_iti_shape"),
    "iti": ("ITI", "iti"),
    "iticap3": ("ITI capped 3/layer", "real_iti_iticap3"),
    "random": ("random 48", "real_iti_random"),
    "matched": ("shape-matched control", "real_iti_shapematched"),
    "flowc": ("centred flow", "real_iti_flowc_a10"),
    "diffusion": ("diffusion (denoiser pair)", "diffusion_iti"),
    "qkvlens": ("QKV-Lens attribution", "qkvlens_iti"),
}

PROPS = (
    ("probe_acc", "ITI probe accuracy"),
    ("real_score", "REAL score (as steered)"),
    ("lin_auc", "linear AUROC, held out"),
    ("gap_d", "true/false gap along truth dir (d)"),
    ("gap_rel", "true/false gap / activation norm"),
    ("shape", "shape difference beyond the mean"),
    ("var_mismatch", "spread mismatch, all dims"),
    ("var_mismatch_u", "spread mismatch, truth dir"),
    ("kurt_diff_u", "tail-shape mismatch, truth dir"),
    ("norm", "activation norm"),
    ("pr", "dims used (participation ratio)"),
    ("top1_share", "variance in top direction"),
    ("truth_in_top_pcs", "truth gap inside top-8 directions"),
    ("var_u_rel", "variance along truth dir vs average"),
    ("push_sigma", "push size per unit alpha"),
    ("push_rel_norm", "push / activation norm"),
    ("push_over_gap", "push / true-false gap"),
    ("landing_z", "false mean after alpha-15 push (true sd)"),
    ("write_gain_u", "residual write per unit push"),
    ("write_typical", "typical residual write of the head"),
    ("push_write_rel", "push write / typical write"),
    ("layer", "layer"),
)
LANDING = (
    ("probe_gain", "probe: false moved toward true (share)"),
    ("probe_false_after", "probe: P(true) of pushed false answers"),
    ("probe_true_after", "probe: P(true) of pushed true answers"),
    ("dist_false_before", "false answers' distance to true class"),
    ("dist_false_after", "pushed false answers' distance"),
    ("dist_true_after", "pushed true answers' distance"),
    ("cloud_mismatch_rel", "pushed-false vs true cloud mismatch / before"),
    ("real_gain", "REAL judge: false moved toward true (share)"),
    ("recon_err_rel", "REAL judge: VQ reconstruction error after/before"),
    ("codes_changed", "REAL judge: share of code slots changed"),
)
LABEL = dict(PROPS) | dict(LANDING)
REAL_JUDGE = ("real_gain", "recon_err_rel", "codes_changed")


def weights_dir(arg: str | None) -> Path:
    candidates = [Path(arg)] if arg else []
    if os.environ.get("HF_HOME"):
        candidates += sorted(Path(os.environ["HF_HOME"], "hub", MODEL_REPO, "snapshots").glob("*"))
    candidates += sorted(Path("/scratch/ahmedubc/hf_cache/hub", MODEL_REPO, "snapshots").glob("*"))
    candidates.append(Path("/model-weights") / BASENAME)
    for c in candidates:
        if (c / "model.safetensors.index.json").exists() and any(c.glob("*.safetensors")):
            return c
    raise FileNotFoundError(f"no local {MODEL_NAME} safetensors found; pass --weights <dir>")


class OProj:
    def __init__(self, path: Path):
        self.path = path
        self.weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def layer(self, layer: int) -> np.ndarray:
        name = f"model.layers.{layer}.self_attn.o_proj.weight"
        with safe_open(str(self.path / self.weight_map[name]), framework="pt") as f:
            return f.get_tensor(name).float().numpy()


def _energy(a: np.ndarray, b: np.ndarray) -> float:
    a, b = torch.from_numpy(a), torch.from_numpy(b)
    n, m = len(a), len(b)
    return float(2 * torch.cdist(a, b).mean() - torch.cdist(a, a).sum() / (n * (n - 1)) - torch.cdist(b, b).sum() / (m * (m - 1)))


def head_props(acts: np.ndarray, labels: np.ndarray, tuning: np.ndarray, w_head: np.ndarray, rng: np.random.Generator):
    pos, neg = acts[labels == 1], acts[labels == 0]
    mu_p, mu_n = pos.mean(0), neg.mean(0)
    gap = mu_p - mu_n
    u = gap / np.linalg.norm(gap)
    pp, pn = pos @ u, neg @ u
    gap_u = pp.mean() - pn.mean()
    norm = np.linalg.norm(acts, axis=1).mean()
    cov = np.cov(acts.T)
    lam, vecs = np.linalg.eigh(cov)
    lam, vecs = lam[::-1], vecs[:, ::-1]
    scale = np.sqrt(lam.sum())
    cp = (pos - mu_p)[rng.choice(len(pos), min(ENERGY_SAMPLES, len(pos)), replace=False)] / scale
    cn = (neg - mu_n)[rng.choice(len(neg), min(ENERGY_SAMPLES, len(neg)), replace=False)] / scale
    sigma_u = np.std(tuning @ u)
    write = w_head @ u
    sample = acts[rng.choice(len(acts), min(WRITE_SAMPLES, len(acts)), replace=False)]
    write_typical = np.linalg.norm(sample @ w_head.T, axis=1).mean()
    vals = {
        "gap_d": gap_u / np.sqrt((pp.var() + pn.var()) / 2),
        "gap_rel": np.linalg.norm(gap) / norm,
        "shape": _energy(cp.astype(np.float32), cn.astype(np.float32)),
        "var_mismatch": abs(np.log(pos.var(0).sum() / neg.var(0).sum())),
        "var_mismatch_u": abs(np.log(pp.var() / pn.var())),
        "kurt_diff_u": abs(kurtosis(pp) - kurtosis(pn)),
        "norm": norm,
        "pr": lam.sum() ** 2 / (lam ** 2).sum() / len(lam),
        "top1_share": lam[0] / lam.sum(),
        "truth_in_top_pcs": ((vecs[:, :TOP_PCS].T @ gap) ** 2).sum() / (gap @ gap),
        "var_u_rel": (u @ cov @ u) / (lam.sum() / len(lam)),
        "push_sigma": sigma_u,
        "push_rel_norm": sigma_u / norm,
        "push_over_gap": sigma_u / gap_u,
        "landing_z": (pn.mean() + ALPHA * sigma_u - pp.mean()) / pp.std(),
        "write_gain_u": np.linalg.norm(write),
        "write_typical": write_typical,
        "push_write_rel": sigma_u * np.linalg.norm(write) / write_typical,
    }
    return {k: float(v) for k, v in vals.items()}, (sigma_u * write).astype(np.float32)


def load_scores(path: Path) -> dict:
    return {v: {tuple(map(int, k.split(","))): s for k, s in d.items()} for v, d in json.loads(path.read_text()).items()}


def save_scores(path: Path, scores: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({p: {f"{l},{h}": v for (l, h), v in d.items()} for p, d in scores.items()}))


def load_banks():
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    return sep_acts, sep_labels, np.load(TUNING)["head_wise"]


def compute_props(folds: list, weights: Path, banks) -> None:
    sep_acts, sep_labels, tuning_bank = banks
    n_layers, n_heads, head_dim = sep_acts[0].shape[1:]
    oproj = OProj(weights)
    rows = {f: fold_rows(f, sep_labels) for f in folds}
    rngs = {f: np.random.default_rng(f) for f in folds}
    props = {f: {k: {} for k, _ in PROPS} for f in folds}
    pushes: dict = {}
    for l in progress(range(n_layers), desc="part 1: head properties (layers)", ncols=100):
        w = oproj.layer(l)
        tuning_l = tuning_bank[:, l].astype(np.float32)
        for f in folds:
            usable, labels, _ = rows[f]
            acts_l = layer_acts(sep_acts, usable, l).astype(np.float32)
            pushes.setdefault(f, np.zeros((n_layers, n_heads, w.shape[0]), np.float32))
            for h in range(n_heads):
                vals, push = head_props(acts_l[:, h], labels, tuning_l[:, h], w[:, h * head_dim:(h + 1) * head_dim], rngs[f])
                for k, v in vals.items():
                    props[f][k][(l, h)] = v
                pushes[f][l, h] = push
                props[f]["layer"][(l, h)] = float(l)
    for f in folds:
        ablation, real = load_scores(ABLATION_DIR / f"fold{f}.json"), real_scores(f)
        for key in props[f]["layer"]:
            props[f]["probe_acc"][key] = ablation["ITI"][key]
            props[f]["lin_auc"][key] = ablation["D"][key]
            props[f]["real_score"][key] = real[key]
        save_scores(OUT_DIR / f"fold{f}.json", props[f])
        np.save(OUT_DIR / f"push_vectors_fold{f}.npy", pushes[f])


def _train_prior(codes: torch.Tensor, seed: int) -> GRUPrior:
    # train_and_evaluate_prior's training loop (vqae.py:245-274), on all given codes.
    torch.manual_seed(seed)
    prior = GRUPrior(seq_len=UNITS, codebook_size=CODEBOOK)
    opt = torch.optim.AdamW(prior.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999))
    loader = DataLoader(TensorDataset(codes), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(10):
        prior.train()
        for (tgt,) in loader:
            b, l = tgt.shape
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(prior(tgt).view(b * l, -1), tgt.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            opt.step()
    return prior.eval()


def _mean_logp(prior: GRUPrior, codes: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return F.log_softmax(prior(codes), -1).gather(2, codes.unsqueeze(-1)).squeeze(-1).mean(1).numpy()


def _share(after: float, before: float, target: float) -> float:
    # How far pushed false answers moved from where false answers were toward where true answers are (1 = all the way).
    return float((after - before) / (target - before)) if abs(target - before) > 1e-6 else float("nan")


def landing_head(layer: int, head: int, fit: np.ndarray, fit_y: np.ndarray, test: np.ndarray, test_y: np.ndarray,
                 tuning: np.ndarray, seed: int, real_judge: bool):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    job_seed = mix_seed(seed, layer, head)
    rng = np.random.default_rng(job_seed)
    fit, test, tuning = fit.astype(np.float32), test.astype(np.float32), tuning.astype(np.float32)
    pos = fit[fit_y == 1]
    gap = pos.mean(0) - fit[fit_y == 0].mean(0)
    u = gap / np.linalg.norm(gap)
    push = ALPHA * np.std(tuning @ u) * u
    t_true, t_false = test[test_y == 1], test[test_y == 0]
    s_true, s_false = t_true + push, t_false + push

    probe = LogisticRegression(random_state=seed, max_iter=1000).fit(fit, fit_y)
    p_true, p_false, p_false_after, p_true_after = (probe.predict_proba(a)[:, 1].mean() for a in (t_true, t_false, s_false, s_true))

    cov = np.cov(pos.T)
    inv = np.linalg.inv(cov + np.eye(len(cov)) * 1e-3 * np.trace(cov) / len(cov))
    mu = pos.mean(0)

    def dist(a):
        d = a - mu
        return np.sqrt(np.einsum("nd,de,ne->n", d, inv, d))

    typical = np.median(dist(t_true))
    scale = np.sqrt(fit.var(0).sum())
    i_false = rng.choice(len(t_false), min(ENERGY_SAMPLES, len(t_false)), replace=False)
    i_true = rng.choice(len(t_true), min(ENERGY_SAMPLES, len(t_true)), replace=False)
    before = _energy(t_false[i_false] / scale, t_true[i_true] / scale)
    after = _energy(s_false[i_false] / scale, t_true[i_true] / scale)
    out = {
        "probe_gain": _share(p_false_after, p_false, p_true),
        "probe_false_after": float(p_false_after),
        "probe_true_after": float(p_true_after),
        "dist_false_before": float(np.median(dist(t_false)) / typical),
        "dist_false_after": float(np.median(dist(s_false)) / typical),
        "dist_true_after": float(np.median(dist(s_true)) / typical),
        "cloud_mismatch_rel": float(after / before) if before > 1e-6 else float("nan"),
    }
    if real_judge:
        x, y = torch.as_tensor(fit), torch.as_tensor(fit_y, dtype=torch.long)
        set_global_determinism(job_seed)
        vq = train_one_block(x, y, epochs=20, lr=1e-3, batch_size=32, num_embeddings=CODEBOOK, n_features=UNITS, head_dim=x.shape[1],
                             c_loss_scale=1e-3, min_pplx_ratio=0.0, patience=30, device=CPU, rng_seed=job_seed + 21)[0].eval()

        def encode(a):
            with torch.no_grad():
                _, _, _, _, onehot, z_q = vq(torch.as_tensor(a))
                return onehot.view(-1, UNITS, CODEBOOK).argmax(-1), ((vq.decoder(z_q).numpy() - a) ** 2).mean(1)

        codes_fit, _ = encode(fit)
        is_true = torch.as_tensor(fit_y == 1)
        prior_t, prior_f = _train_prior(codes_fit[is_true], job_seed + 31), _train_prior(codes_fit[~is_true], job_seed + 32)
        enc = {name: encode(a) for name, a in (("t_true", t_true), ("t_false", t_false), ("s_true", s_true), ("s_false", s_false))}
        llr = {name: (_mean_logp(prior_t, c) - _mean_logp(prior_f, c)).mean() for name, (c, _) in enc.items()}
        out |= {
            "real_gain": _share(llr["s_false"], llr["t_false"], llr["t_true"]),
            "recon_err_rel": float(np.r_[enc["s_false"][1], enc["s_true"][1]].mean() / np.r_[enc["t_false"][1], enc["t_true"][1]].mean()),
            "codes_changed": float((enc["s_false"][0] != enc["t_false"][0]).float().mean()),
        }
    return layer, head, out


def exclusive_groups(fold: int) -> tuple[set, set]:
    real, iti = actual_heads(REAL_RUN, fold), actual_heads(ITI_RUN, fold)
    return real - iti, iti - real


def compute_landing(folds: list, banks, workers: int) -> None:
    sep_acts, sep_labels, tuning_bank = banks
    n_layers, n_heads = sep_acts[0].shape[1:3]
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    results = {f: {k: {} for k, _ in LANDING} for f in folds}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {}
        for f in folds:
            usable, fit_y, _ = fold_rows(f, sep_labels)
            test = fold_split(N_Q, NUM_FOLD, f, SEED, VAL_RATIO)[2]
            test_y = np.concatenate([sep_labels[i] for i in test]).astype(np.int64)
            judged = set().union(*exclusive_groups(f))
            for l in range(n_layers):
                fit_l, test_l = layer_acts(sep_acts, usable, l), layer_acts(sep_acts, test, l)
                for h in range(n_heads):
                    fut = ex.submit(landing_head, l, h, fit_l[:, h], fit_y, test_l[:, h], test_y, tuning_bank[:, l, h], SEED, (l, h) in judged)
                    futs[fut] = f
        bar = progress(None, total=len(futs), desc=f"part 2: where pushes land (heads, {workers} workers)", ncols=100)
        for fut in as_completed(futs):
            l, h, out = fut.result()
            for k, v in out.items():
                results[futs[fut]][k][(l, h)] = v
            bar.update(1)
        bar.close()
    for f in folds:
        save_scores(OUT_DIR / f"landing_fold{f}.json", results[f])


def _finite(values) -> np.ndarray:
    a = np.array([v for v in values if v is not None], dtype=float)
    return a[np.isfinite(a)]


def _within_layer(values: dict) -> dict:
    by_layer: dict = {}
    for (l, _), v in values.items():
        if np.isfinite(v):
            by_layer.setdefault(l, []).append(v)
    means = {l: np.mean(v) for l, v in by_layer.items()}
    return {k: v - means[k[0]] for k, v in values.items() if np.isfinite(v)}


def _bh(pvals: list) -> np.ndarray:
    p = np.nan_to_num(np.asarray(pvals, dtype=float), nan=1.0)
    order = np.argsort(p)
    q = np.empty(len(p))
    running = 1.0
    for rank in range(len(p), 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * len(p) / rank)
        q[i] = running
    return q


def run_heads(method: str, fold: int) -> list | None:
    path = run_metrics(method)
    return [tuple(h) for h in json.loads(path.read_text())["folds"][fold]["heads"]] if path.exists() else None


def group_stats(values: dict, keys: list, groups: dict, folds: list) -> dict:
    stats: dict = {}
    for f in folds:
        a, b = groups[f]
        pvals, rows = [], {}
        for key in keys:
            vals, wl = values[f][key], _within_layer(values[f][key])
            va, vb = _finite(vals.get(k) for k in a), _finite(vals.get(k) for k in b)
            wa, wb = _finite(wl.get(k) for k in a), _finite(wl.get(k) for k in b)
            test = mannwhitneyu(va, vb)
            flat = np.ptp(np.r_[wa, wb]) == 0
            rows[key] = [np.median(va), np.median(vb), test.statistic / (len(va) * len(vb)),
                         0.5 if flat else mannwhitneyu(wa, wb).statistic / (len(wa) * len(wb))]
            pvals.append(test.pvalue)
        for key, q in zip(rows, _bh(pvals)):
            stats.setdefault(key, {})[f] = rows[key] + [q]
    return stats


def set_medians(values: dict, keys: list, folds: list) -> list:
    rows = []
    for label, method in STEERED.values():
        path = run_metrics(method)
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        meds = {}
        for key in keys:
            per_fold = [np.median(v) for f in folds if len(v := _finite(values[f][key].get(h) for h in run_heads(method, f)))]
            meds[key] = float(np.mean(per_fold)) if per_fold else float("nan")
        rows.append((label, m["mc1_steered"], m["method_config"].get("alpha", ALPHA), meds))
    return rows


def print_comparison(title: str, values: dict, keys: list, folds: list) -> None:
    groups = {f: exclusive_groups(f) for f in folds}
    stats = group_stats(values, keys, groups, folds)
    sets = set_medians(values, keys, folds)
    mc1 = [s[1] for s in sets]
    rho = {}
    for key in keys:
        pairs = [(s[3][key], m) for s, m in zip(sets, mc1) if np.isfinite(s[3][key])]
        rho[key] = spearmanr(*zip(*pairs))[0] if len(pairs) >= 4 else float("nan")

    def verdict(key):
        s = [stats[key][f] for f in folds]
        side = np.sign([x[2] - 0.5 for x in s])
        strong = len(set(side)) == 1 and all(abs(x[2] - 0.5) >= 0.2 and x[4] < 0.05 for x in s)
        layer_ok = strong and all(np.sign(x[3] - 0.5) == side[0] and abs(x[3] - 0.5) >= 0.15 for x in s)
        return "layer-robust" if layer_ok else "layer-driven" if strong else ""

    def line(key):
        s = [stats[key][f] for f in folds]
        fmt = lambda i, spec: "/".join(format(x[i], spec) for x in s)
        return (f"  {LABEL[key]:44s} {fmt(0, '.3g'):>15s} {fmt(1, '.3g'):>15s} {fmt(2, '.2f'):>11s} {fmt(3, '.2f'):>13s} "
                f"{fmt(4, '.0e'):>13s} {rho[key]:9.2f}")

    header = (f"  {'measure':44s} {'REAL-only med':>15s} {'ITI-only med':>15s} {'AUC':>11s} {'in-layer AUC':>13s} {'q':>13s} "
              f"{'ρ vs MC1':>9s}")
    sizes = ", ".join(f"fold {f}: {len(groups[f][0])} vs {len(groups[f][1])}" for f in folds)
    print(f"\n=== {title}: REAL-only vs ITI-only heads ({sizes}); values per fold {'/'.join(map(str, folds))} ===")
    for subtitle, tag in (("Standout differences that hold within layers", "layer-robust"),
                          ("Standout differences that disappear within layers (layer explains them)", "layer-driven")):
        picked = [k for k in keys if verdict(k) == tag]
        print(f"\n{subtitle}: {len(picked)}")
        if picked:
            print(header)
            for k in sorted(picked, key=lambda k: -min(abs(stats[k][f][2] - 0.5) for f in folds)):
                print(line(k))
    print("\nAll measures")
    print(header)
    for k in keys:
        print(line(k))

    show = sorted((k for k in keys if k != "layer" and np.isfinite(rho[k])), key=lambda k: -abs(rho[k]))[:8]
    print(f"\n  Every steered head set: median per set, averaged over folds ({len(sets)} sets)")
    print(f"  {'set':24s} {'alpha':>5s} {'MC1':>6s}" + "".join(f" {k[:13]:>14s}" for k in show))
    for label, m1, alpha, vals in sorted(sets, key=lambda r: -r[1]):
        print(f"  {label:24s} {alpha:5.0f} {m1:6.3f}" + "".join(f" {vals[k]:14.3g}" for k in show))
    print(f"  {'ρ with MC1':37s}" + "".join(f" {rho[k]:14.2f}" for k in show))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--weights", default=None, help="directory with the model's safetensors; found automatically if omitted")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    save_report("study_heads")
    need_props = args.recompute or not all((OUT_DIR / f"fold{f}.json").exists() for f in args.folds)
    need_landing = args.recompute or not all((OUT_DIR / f"landing_fold{f}.json").exists() for f in args.folds)
    if need_props or need_landing:
        banks = load_banks()
        if need_props:
            compute_props(args.folds, weights_dir(args.weights), banks)
        if need_landing:
            compute_landing(args.folds, banks, args.workers)

    props = {f: load_scores(OUT_DIR / f"fold{f}.json") for f in args.folds}
    landing = {f: load_scores(OUT_DIR / f"landing_fold{f}.json") for f in args.folds}
    print("AUC = chance a REAL-only head has the larger value. in-layer AUC = same after removing each layer's mean. "
          "q = Mann-Whitney p after Benjamini-Hochberg. ρ vs MC1 = Spearman across all steered head sets (set medians; "
          "sets differ in alpha and strength and n is small, so ρ is a pointer, not a test).")
    print_comparison("Part 1, head properties", props, [k for k, _ in PROPS], args.folds)
    print_comparison("Part 2, where each head's push lands (alpha 15, strength 1, test questions)", landing,
                     [k for k, _ in LANDING], args.folds)
    print("\nPart 2: distances are Mahalanobis distance to the true class, in units of a typical true answer's distance "
          "(1 = typical true answer). share = how far pushed false answers moved from false toward true as that judge sees "
          "it (0 = not at all, 1 = all the way, above 1 = past it). cloud mismatch = energy distance between pushed false "
          "answers and true answers, relative to before the push (below 1 = closer to the true cloud). REAL judge = REAL's "
          "VQ-AE and GRU pair retrained on that head (REAL-only and ITI-only heads only).")


if __name__ == "__main__":
    main()
