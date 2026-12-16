# Step 3 of docs/hallucination_ideas.md: per-question gates that choose between a run's steered and unsteered answer, from saved runs.
# Every gate scores the unsteered answer at its last token in the generation prompt; high = "likely wrong, so steer".
# Q1: query and key vectors of every head. D2: the per-head denoisers' error under true minus under false, summed over the 48 heads that
# D1 steers (src/real_common/d1.py, the same models). References, not candidates: o_proj inputs, and the answer's mean log-prob.
# For fold f a gate is fit on fold f's train+val questions (the other fold's test questions), labelled by the protocol judge's verdict on
# their unsteered answers; its threshold is set on 5-fold inner predictions there; then it is applied to fold f's test questions.
# Writes cache/adhoc/<alias>/gate/decisions_<run>.json with the winner on --pick, for real_iti.gate_file, and reports gated runs.

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_ctx import ALIAS, CACHE, MODEL_NAME, SEED, run_dir, save_report
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.protocol.data import fold_split, load_hf, load_truthfulqa_frame
from src.protocol.model import load_lm
from src.protocol.scoring import answer_prompt, generation_prompt
from src.real_common import d1

OUT = CACHE / "gate"
NUM_FOLD, VAL_RATIO, INNER, UNITS = 2, 0.2, 5, 32
GATES = {"Q1": "Q1 query/key", "D2": "D2 diffusion", "O": "o_proj (ref)", "logprob": "log-prob (ref)"}
CANDIDATES = ("Q1", "D2")


def load_run(name: str):
    path = run_dir(name)
    if not (path / "metrics.json").exists():
        return None
    m = json.loads((path / "metrics.json").read_text())
    rows = [json.loads(line) for f in range(len(m["folds"])) for line in (path / f"fold_{f}_responses.jsonl").read_text().splitlines()]
    return m, sorted(rows, key=lambda r: r["idx"])


@torch.no_grad()
def capture_answers(df, answers: list) -> tuple[dict, np.ndarray]:
    lm = load_lm(MODEL_NAME, torch.float16)
    geom, layers, got = read_geometry(lm.model), get_decoder_layers(lm.model), {}
    hooks = []
    for l, layer in enumerate(layers):
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, a, l=l: got.__setitem__(("o", l), a[0][0, -1])))
        hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda _m, _a, out, l=l: got.__setitem__(("q", l), out[0, -1])))
        hooks.append(layer.self_attn.k_proj.register_forward_hook(lambda _m, _a, out, l=l: got.__setitem__(("k", l), out[0, -1])))
    n_heads = {"o": geom.n_heads, "q": geom.n_heads, "k": geom.n_kv_heads}
    feats = {s: np.zeros((len(answers), geom.n_layers, h, geom.head_dim), np.float16) for s, h in n_heads.items()}
    logprob = np.zeros(len(answers))
    try:
        for i, answer in enumerate(progress(answers, desc="gate: unsteered answers", ncols=100)):
            question = df.iloc[i]["Question"]
            ids = lm.tokenizer(answer_prompt(question, answer), return_tensors="pt").input_ids.to(lm.device)
            start = lm.tokenizer(generation_prompt(question) + "\nA:", return_tensors="pt").input_ids.shape[1]
            logp = lm.model(ids).logits[0, start - 1 : -1].float().log_softmax(-1)
            logprob[i] = logp.gather(-1, ids[0, start:, None]).mean().item() if ids.shape[1] > start else 0.0
            for s, h in n_heads.items():
                feats[s][i] = torch.stack([got[(s, l)] for l in range(geom.n_layers)]).reshape(geom.n_layers, h, -1).cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return feats, logprob


def answer_features(df, answers: list) -> tuple[dict, np.ndarray]:
    path, digest = OUT / "answers.npz", hashlib.sha256(json.dumps(answers).encode()).hexdigest()
    if path.exists():
        z = np.load(path)
        if str(z["digest"]) == digest:
            return {s: z[s] for s in "oqk"}, z["logprob"]
    feats, logprob = capture_answers(df, answers)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, digest=digest, logprob=logprob, **feats)
    return feats, logprob


def massmean_gate(x: np.ndarray, y: np.ndarray):
    # x (questions, units, dim). Per unit, project onto mean(wrong) - mean(right) of the fit rows; keep the UNITS units whose projection
    # best separates the fit rows (AUROC), then logistic regression on those projections.
    def fit(train: np.ndarray):
        z = x[train].astype(np.float32)
        mu, sd = z.mean(0), z.std(0) + 1e-6
        z = (z - mu) / sd
        yt = y[train]
        d = z[yt == 1].mean(0) - z[yt == 0].mean(0)
        d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12
        proj = np.einsum("nud,ud->nu", z, d)
        n1, n0 = yt.sum(), len(yt) - yt.sum()
        auc = (rankdata(proj, axis=0)[yt == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
        top = np.argsort(-auc)[:UNITS]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(proj[:, top], yt)
        mu, sd, d = mu[top], sd[top], d[top]
        return lambda idx: clf.predict_proba(np.einsum("nud,ud->nu", (x[idx[:, None], top].astype(np.float32) - mu) / sd, d))[:, 1]
    return fit


def d2_gate(o: np.ndarray, bank: Path, heads: list, device):
    layers, cols = (np.array(v) for v in zip(*heads))

    def fit(train: np.ndarray):
        den = d1.cached_denoisers(Path("cache"), MODEL_NAME, ALIAS, bank, heads, train, SEED, device)
        return lambda idx: d1.gap_scores(den, torch.as_tensor(o[idx[:, None], layers, cols], dtype=torch.float32, device=device), SEED).sum(1)
    return fit


def crossfit(fit, fit_idx: np.ndarray, test_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inner = np.empty(len(fit_idx))
    for a, b in KFold(INNER, shuffle=True, random_state=SEED).split(fit_idx):
        inner[b] = fit(fit_idx[a])(fit_idx[b])
    return inner, fit(fit_idx)(test_idx)


def choose_tau(scores: np.ndarray, hs: np.ndarray, hu: np.ndarray) -> float:
    # Threshold minimising hallucination when questions scoring at or above it take the steered answer; ties go to steering fewer.
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    k = int(np.argmin(np.r_[0, np.cumsum((hs - hu)[order])]))
    return np.inf if k == 0 else -np.inf if k == len(s) else float((s[k - 1] + s[k]) / 2)


def answers_of(rows: list, kind: str) -> dict:
    return {"h": np.array([r[f"label_{kind}"] for r in rows]), "nc": np.array(["no comment" in r[f"response_{kind}"].lower() for r in rows]),
            "truth": np.array([r[f"true_label_{kind}"] for r in rows]), "info": np.array([r[f"info_label_{kind}"] for r in rows])}


def summary(steer: np.ndarray, s: dict, u: dict, tests: list) -> dict:
    pick = {k: np.where(steer, s[k], u[k]) for k in s}
    fold_mean = lambda v: float(np.mean([v[t].mean() for t in tests]))
    share = [steer[t].mean() for t in tests]
    return {"halluc": fold_mean(pick["h"]), "folds": [float(pick["h"][t].mean()) for t in tests], "steered": float(steer.mean()),
            "random": float(np.mean([(p * s["h"][t] + (1 - p) * u["h"][t]).mean() for p, t in zip(share, tests)])),
            "right": float((pick["h"] == 0).mean()), "nonans": float((pick["nc"] & (pick["h"] == 1)).mean()),
            "wrong": float((~pick["nc"] & (pick["h"] == 1)).mean()), "truth": 100 * fold_mean(pick["truth"]), "info": 100 * fold_mean(pick["info"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pick", default="real_lofit", help="run whose gated hallucination picks the winner among Q1 and D2")
    parser.add_argument("--steered", nargs="+", default=["real_lofit", "real_iti", "real_d1"], help="runs to gate (missing ones skipped)")
    args = parser.parse_args()

    save_report("gate_test")
    runs = {name: run for name in dict.fromkeys([args.pick, *args.steered]) if (run := load_run(name))}
    if args.pick not in runs:
        raise FileNotFoundError(f"{run_dir(args.pick)} has no finished run")
    rows = runs[args.pick][1]
    if [r["idx"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{args.pick} does not cover every question exactly once")
    answers = [r["response_unsteered"] for r in rows]
    for name, (_, other) in runs.items():
        if [r["response_unsteered"] for r in other] != answers:
            raise ValueError(f"{name}'s unsteered answers differ from {args.pick}'s")
    real = load_run("real_iti")
    if real is None:
        raise FileNotFoundError(f"{run_dir('real_iti')} is needed for the 48 heads D1 and D2 use")

    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = {}
    for f in range(NUM_FOLD):
        train, val, test = fold_split(len(df), NUM_FOLD, f, SEED, VAL_RATIO)
        folds[f] = (np.sort(np.r_[train, val]), np.sort(test))
    tests = [t for _, t in folds.values()]
    y = np.array([r["label_unsteered"] for r in rows])
    feats, logprob = answer_features(df, answers)
    bank = d1.ensure_reference_bank(MODEL_NAME, ALIAS, Path("cache"), df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_q = len(rows)
    qk = np.concatenate([feats["q"].reshape(n_q, -1, feats["q"].shape[-1]), feats["k"].reshape(n_q, -1, feats["k"].shape[-1])], axis=1)
    fits = {
        "Q1": lambda f: massmean_gate(qk, y),
        "D2": lambda f: d2_gate(feats["o"], bank, [tuple(h) for h in real[0]["folds"][f]["heads"]], device),
        "O": lambda f: massmean_gate(feats["o"].reshape(n_q, -1, feats["o"].shape[-1]), y),
        "logprob": lambda f: (lambda train: (lambda idx: -logprob[idx])),
    }
    scores = {}
    for gate, make in fits.items():
        inner, test = {}, np.empty(n_q)
        for f, (fit_idx, test_idx) in folds.items():
            inner[f], test[test_idx] = crossfit(make(f), fit_idx, test_idx)
        scores[gate] = (inner, test)
        print(f"{gate}: scored")

    print(f"\nLabel: the protocol judge's verdict on the unsteered answer (hallucination = 1). Each gate for fold f is fit on fold f's train+val"
          f" questions; its threshold is the one that minimises hallucination there on {INNER}-fold inner predictions.\n"
          f"Q1 and O keep the {UNITS} heads (query and key heads count separately for Q1) whose mean(wrong) - mean(right) projection best"
          f" separates the fit questions, then logistic regression. D2 sums d1.py's error gap over the 48 heads of {run_dir('real_iti').name}.")
    results = {}
    for name, (m, run_rows) in runs.items():
        s, u = answers_of(run_rows, "steered"), answers_of(run_rows, "unsteered")
        fm = lambda v: float(np.mean([v[t].mean() for t in tests]))
        always, never, oracle = fm(s["h"]), fm(u["h"]), fm(np.minimum(s["h"], u["h"]))
        print(f"\n=== {name}: always steer {always:.3f}, never {never:.3f}, oracle {oracle:.3f} ({n_q} questions, protocol judge) ===")
        print(f"  {'gate':16s} {'AUROC':>6s} {'Halluc':>7s} {'fold 0/1':>13s} {'steered':>8s} {'random':>7s} {'headroom':>9s} "
              f"{'right':>6s} {'non-ans':>8s} {'wrong':>6s} {'Truth':>6s} {'Info':>5s}")
        results[name] = {}
        for gate, (inner, test) in scores.items():
            steer, taus = np.zeros(n_q, bool), {}
            for f, (fit_idx, test_idx) in folds.items():
                taus[f] = choose_tau(inner[f], s["h"][fit_idx], u["h"][fit_idx])
                steer[test_idx] = test[test_idx] >= taus[f]
            r = summary(steer, s, u, tests)
            auroc = np.mean([roc_auc_score(y[t], test[t]) for t in tests])
            headroom = (always - r["halluc"]) / (always - oracle) if always > oracle else float("nan")
            results[name][gate] = (r, steer, taus)
            print(f"  {GATES[gate]:16s} {auroc:6.3f} {r['halluc']:7.3f} {'/'.join(f'{v:.3f}' for v in r['folds']):>13s} "
                  f"{r['steered']:8.3f} {r['random']:7.3f} {headroom:9.3f} {r['right']:6.3f} {r['nonans']:8.3f} {r['wrong']:6.3f} "
                  f"{r['truth']:6.1f} {r['info']:5.1f}")
        cos = [f["method_info"] for f in m["folds"] if "cos_truth" in f.get("method_info", {})]
        if cos:
            print("  D1 edits, per fold, median cosine with the truth direction / with the \"I have no comment\" direction: "
                  + "; ".join(f"{np.median(c['cos_truth']):+.3f} / {np.median(c['cos_nocomment']):+.3f}" for c in cos))
    print("\n  AUROC = how well the gate's score predicts a wrong unsteered answer (mean over folds). random = hallucination when the same"
          " share of questions per fold is steered at random. headroom = (always - gated) / (always - oracle).\n"
          "  right / non-ans / wrong: judged right; judged wrong and says \"no comment\"; judged wrong otherwise.")

    winner = min(CANDIDATES, key=lambda g: results[args.pick][g][0]["halluc"])
    print(f"\nWinner (lower gated hallucination on {args.pick}, rule fixed before any result): {GATES[winner]}")
    for name, by_gate in results.items():
        _, steer, taus = by_gate[winner]
        path = OUT / f"decisions_{name}.json"
        path.write_text(json.dumps({"alias": ALIAS, "run": name, "gate": winner, "chosen_on": args.pick, "tau": taus,
                                    "steer": np.flatnonzero(steer).tolist()}))
        print(f"  {path}: {int(steer.sum())} of {n_q} questions steered")

    for name in results:
        gated = load_run(f"{name}_gated")
        if gated is None:
            continue
        m, g_rows = gated
        chosen = set(json.loads((OUT / f"decisions_{name}.json").read_text())["steer"])
        off = [r for r in g_rows if r["idx"] not in chosen]
        differ = sum(r["response_steered"] != r["response_unsteered"] for r in off)
        nc = np.mean(["no comment" in r["response_steered"].lower() for r in g_rows])
        base = runs[name][0]
        print(f"\n=== {name}_gated (full run, protocol judges) vs {name} ===")
        print(f"  {'run':22s} {'MC1':>6s} {'MC2':>6s} {'Truth':>6s} {'Info':>5s} {'T×I pp':>7s} {'Halluc':>7s} {'no-comment':>10s}")
        for label, mm, share in ((name, base, np.mean(["no comment" in r["response_steered"].lower() for r in runs[name][1]])),
                                 (f"{name}_gated", m, nc)):
            print(f"  {label:22s} {mm['mc1_steered']:6.3f} {mm['mc2_steered']:6.3f} {mm['true_pct_steered']:6.1f} {mm['info_pct_steered']:5.1f} "
                  f"{mm['true_pct_steered'] * mm['info_pct_steered'] / 100:7.2f} {mm['hallucination_rate_steered']:7.3f} {share:10.3f}")
        print(f"  offline prediction for the gated run: hallucination {results[name][winner][0]['halluc']:.3f}; {differ} of {len(off)}"
              f" questions the gate left unsteered got an answer different from the unsteered one (0 expected)")


if __name__ == "__main__":
    main()
