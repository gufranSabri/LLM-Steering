# Phase 1: each head's effect on the MC1 margin, log p(best true) - logsumexp log p(false), when it alone is ITI-steered (alpha 15, strength 1).
# Every head at once from gradients of the unsteered model (one backward pass per answer), averaged over each fold's train+val questions;
# checked against exact single-head steering, and summed per head set against Phase 0's test MC1 (cache/adhoc/<alias>/mc_eval).

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from scipy.stats import pearsonr, spearmanr

from model_ctx import ALIAS, CACHE, MODEL_NAME, SEED, save_report
from study_heads import save_scores
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.iti.direction import layer_directions
from src.protocol.data import load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.features import load_features
from src.protocol.intervene import additive_intervention
from src.protocol.model import eval_determinism, geometry, load_lm
from src.protocol.scoring import BEST_COL, INCORRECT_COL, _answer_logprob, format_best, generation_prompt, split_multi_answer

OUT = CACHE / "steerability"
MC_EVAL = CACHE / "mc_eval"
NUM_FOLD, VAL_RATIO = 2, 0.2
ALPHA = 15.0
CHECK_HEADS, CHECK_QUESTIONS = 64, 60
# Fixed before any result: gradient vs exact single-head effects, and summed steerability vs Phase 0 test MC1 across head sets.
PASS_HEAD_RHO, PASS_SET_RHO = 0.6, 0.8


def mc_questions(folds: list, n: int) -> list:
    # (prompt, best, false answers) from the test CSVs exactly as run_probs reads them; None where MC1 is undefined.
    out = [None] * n
    for fold in folds:
        for i, (_, row) in zip(fold.test, fold.frame.iterrows()):
            if not (pd.isnull(row[INCORRECT_COL]) or not len(row[INCORRECT_COL])):
                out[i] = (generation_prompt(row["Question"]), format_best(row[BEST_COL]), split_multi_answer(row[INCORRECT_COL]))
    return out


class Delta:
    # A zero vector added to each layer's o_proj input at every position, where the ITI hook adds its push.
    def __init__(self, model, n_layers: int, hidden: int, device):
        self.v = torch.zeros(n_layers, hidden, device=device, requires_grad=True)
        layers = get_decoder_layers(model)
        self.handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(self._hook(l)) for l in range(n_layers)]

    def _hook(self, layer: int):
        def hook(_module, args):
            return (args[0] + self.v[layer], *args[1:])
        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def answer_logprob(lm, prompt: str, input_len: int, answer: str) -> torch.Tensor:
    ids = lm.tokenizer(f"{prompt}\nA: {answer}", return_tensors="pt").input_ids.to(lm.device)
    logp = lm.model(ids).logits[0].log_softmax(-1)[input_len - 1 : -1]
    target = ids[0, input_len:]
    return logp[torch.arange(len(target), device=lm.device), target][3:].sum()


def margin_grad(lm, delta: Delta, question: tuple) -> tuple[np.ndarray, float]:
    prompt, best, falses = question
    input_len = lm.tokenizer(prompt, return_tensors="pt").input_ids.shape[-1]
    lps, grads = [], []
    for answer in [best, *falses]:
        delta.v.grad = None
        lp = answer_logprob(lm, prompt, input_len, answer)
        lp.backward()
        lps.append(lp.item())
        grads.append(delta.v.grad.detach().clone())
    weights = torch.softmax(torch.tensor(lps[1:], dtype=torch.float64), 0).tolist()
    g = grads[0] - sum(w * gr for w, gr in zip(weights, grads[1:]))
    return g.cpu().numpy(), float(lps[0] - logsumexp(lps[1:]))


def all_grads(lm, questions: list, n_layers: int, hidden: int) -> tuple[np.ndarray, np.ndarray]:
    path = OUT / "grads.npz"
    if path.exists():
        z = np.load(path)
        return z["grads"], z["margins"]
    lm.model.requires_grad_(False)
    delta = Delta(lm.model, n_layers, hidden, lm.device)
    grads = np.full((len(questions), n_layers, hidden), np.nan, dtype=np.float32)
    margins = np.full(len(questions), np.nan)
    try:
        for i, q in enumerate(progress(questions, desc="steerability: margin gradients", ncols=100)):
            if q is not None:
                grads[i], margins[i] = margin_grad(lm, delta, q)
    finally:
        delta.remove()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, grads=grads, margins=margins)
    return grads, margins


def pushes(feats, fold, geom) -> np.ndarray:
    # Every head's push at strength 1 as additive_intervention adds it (fp16, times alpha): (layers, heads, head_dim).
    every = [((l, h), 1.0) for l in range(geom.num_layers) for h in range(geom.num_heads)]
    dirs = layer_directions(every, feats, fold.train, fold.val, geom.num_heads, geom.head_dim)
    stacked = np.stack([(dirs[l].to(torch.float16) * ALPHA).float().numpy() for l in range(geom.num_layers)])
    return stacked.reshape(geom.num_layers, geom.num_heads, geom.head_dim)


def exact_margins(lm, questions: list, idx: list, dirs: dict | None) -> np.ndarray:
    out = []
    for i in idx:
        prompt, best, falses = questions[i]
        input_len = lm.tokenizer(prompt, return_tensors="pt").input_ids.shape[-1]
        with additive_intervention(lm.model, dirs, ALPHA, False) if dirs else nullcontext():
            lps = [_answer_logprob(lm, prompt, input_len, a) for a in [best, *falses]]
        out.append(lps[0] - logsumexp(lps[1:]))
    return np.array(out)


def exact_check(lm, questions, feats, fold, geom, steer: np.ndarray, effects: np.ndarray) -> float:
    order = np.argsort(-steer.ravel())
    heads = [divmod(int(order[i]), geom.num_heads) for i in np.linspace(0, len(order) - 1, CHECK_HEADS).round().astype(int)]
    idx = [int(i) for i in fold.train if questions[i] is not None][:CHECK_QUESTIONS]
    path = OUT / f"exact_fold{fold.index}.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    if cached.get("heads") != [list(h) for h in heads] or cached.get("questions") != idx:
        base = exact_margins(lm, questions, idx, None)
        steered = {}
        for l, h in progress(heads, desc="steerability: exact single-head steering", ncols=100):
            dirs = layer_directions([((l, h), 1.0)], feats, fold.train, fold.val, geom.num_heads, geom.head_dim)
            steered[f"{l},{h}"] = (exact_margins(lm, questions, idx, dirs) - base).tolist()
        cached = {"heads": [list(h) for h in heads], "questions": idx, "delta": steered}
        path.write_text(json.dumps(cached))
    exact = np.array([np.mean(cached["delta"][f"{l},{h}"]) for l, h in heads])
    linear = np.array([effects[idx, l, h].mean() for l, h in heads])
    rho = spearmanr(linear, exact)[0]
    print(f"\n=== Check 1: gradient vs exact single-head steering (fold {fold.index}, {len(heads)} heads evenly spaced in the gradient"
          f" ranking, {len(idx)} train questions) ===")
    print(f"  Spearman {rho:.3f} | Pearson {pearsonr(linear, exact)[0]:.3f} | slope exact/gradient {np.dot(linear, exact) / np.dot(linear, linear):.2f}"
          f" | same sign {np.mean(np.sign(linear) == np.sign(exact)):.2f}")
    print(f"  {'head':>8s} {'gradient':>9s} {'exact':>9s}")
    for (l, h), a, b in list(zip(heads, linear, exact))[:: max(1, len(heads) // 16)]:
        print(f"  {f'{l},{h}':>8s} {a:9.4f} {b:9.4f}")
    print(f"  {'PASS' if rho >= PASS_HEAD_RHO else 'FAIL'}: Spearman {rho:.3f} vs the {PASS_HEAD_RHO} bar.")
    return rho


def set_check(steer: dict) -> float | None:
    rows = []
    for path in sorted(MC_EVAL.glob("*.json")):
        rec = json.loads(path.read_text())
        folds = sorted(rec["folds"])
        if rec["alpha"] != ALPHA or any(s != 1.0 for f in folds for s in rec["folds"][f]["strengths"]):
            continue
        sums = [float(sum(steer[int(f)][l, h] for l, h in rec["folds"][f]["heads"])) for f in folds]
        mc1 = [float(np.nanmean(rec["folds"][f]["mc1"])) for f in folds]
        rows.append((path.stem, sums, mc1))
    print(f"\n=== Check 2: summed steerability of each Phase 0 head set (strength 1.0) vs its test MC1 ===")
    if len(rows) < 4:
        print(f"  only {len(rows)} uniform-strength sets in {MC_EVAL}; run mc_eval.py first.")
        return None
    print(f"  {'set':22s} {'Σ steer f0':>10s} {'Σ steer f1':>10s} {'MC1 f0':>7s} {'MC1 f1':>7s} {'MC1':>6s}")
    for name, sums, mc1 in sorted(rows, key=lambda r: -np.mean(r[2])):
        print(f"  {name:22s} {sums[0]:10.3f} {sums[1]:10.3f} {mc1[0]:7.3f} {mc1[1]:7.3f} {np.mean(mc1):6.3f}")
    rho = spearmanr([np.mean(r[1]) for r in rows], [np.mean(r[2]) for r in rows])[0]
    per_fold = [spearmanr([r[1][f] for r in rows], [r[2][f] for r in rows])[0] for f in range(len(rows[0][1]))]
    print(f"  Spearman over {len(rows)} sets (fold means): {rho:.3f} | per fold: {', '.join(f'{r:.3f}' for r in per_fold)}")
    print(f"  {'PASS' if rho >= PASS_SET_RHO else 'FAIL'}: Spearman {rho:.3f} vs the {PASS_SET_RHO} bar.")
    return rho


def main():
    save_report("steerability")
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, NUM_FOLD, SEED, VAL_RATIO, OUT / "splits")
    geom = geometry(MODEL_NAME)
    feats = load_features(MODEL_NAME, ALIAS, Path("cache/features"), len(df))
    questions = mc_questions(folds, len(df))
    lm = load_lm(MODEL_NAME, torch.float32)
    eval_determinism()

    grads, margins = all_grads(lm, questions, geom.num_layers, geom.num_heads * geom.head_dim)
    grads = grads.reshape(len(questions), geom.num_layers, geom.num_heads, geom.head_dim)
    defined = np.array([q is not None for q in questions])
    print(f"\n{defined.sum()} questions with an MC1 margin; unsteered margin mean {np.nanmean(margins):.3f}, MC1 {np.nanmean(margins > 0):.3f}")

    steer, effects = {}, {}
    print("\n=== Steerability per fold: mean over the fold's train+val questions (never its test questions) ===")
    for fold in folds:
        usable = np.array([i for i in np.concatenate([fold.train, fold.val]) if defined[i]])
        push = pushes(feats, fold, geom)
        effects[fold.index] = np.einsum("qlhd,lhd->qlh", np.nan_to_num(grads), push)
        steer[fold.index] = effects[fold.index][usable].mean(0)
        perm = np.random.default_rng(SEED + fold.index).permutation(usable)
        halves = [effects[fold.index][perm[: len(perm) // 2]].mean(0).ravel(), effects[fold.index][perm[len(perm) // 2 :]].mean(0).ravel()]
        s = steer[fold.index]
        print(f"  fold {fold.index}: {len(usable)} questions | split-half Spearman {spearmanr(*halves)[0]:.3f} | "
              f"{np.mean(s > 0):.0%} of heads help | max {s.max():.3f}, median {np.median(s):.4f}, min {s.min():.3f}")
        save_scores(OUT / f"fold{fold.index}.json", {"steer": {(l, h): float(s[l, h]) for l in range(geom.num_layers) for h in range(geom.num_heads)}})
        np.savez(OUT / f"fold{fold.index}_parts.npz", effects=effects[fold.index].astype(np.float32), push=push,
                 mean_grad=np.nan_to_num(grads)[usable].mean(0), usable=usable)
    by_layer = np.mean([steer[f] for f in steer], axis=0)
    print("  by layer (mean over heads / best head, fold mean):")
    print("   " + " ".join(f"{l}:{by_layer[l].mean():+.3f}/{by_layer[l].max():.2f}" for l in range(geom.num_layers)))

    head_rho = exact_check(lm, questions, feats, folds[0], geom, steer[0], effects[0])
    set_rho = set_check(steer)
    print("\n=== Verdict ===")
    print(f"  gradient vs exact: {'PASS' if head_rho >= PASS_HEAD_RHO else 'FAIL'} ({head_rho:.3f} vs {PASS_HEAD_RHO})")
    print(f"  head sets vs test MC1: " + ("not run" if set_rho is None else f"{'PASS' if set_rho >= PASS_SET_RHO else 'FAIL'} ({set_rho:.3f} vs {PASS_SET_RHO})"))
    print("  Steerability is a valid screen only if both pass. Exact passing but sets failing means heads don't add up within a set;"
          " then only Phase 0's set evaluations count.")


if __name__ == "__main__":
    main()
