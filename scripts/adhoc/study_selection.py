# How REAL and ITI choose heads (A1 score drivers, A2 inside REAL) and what each set's push does (B1 geometry, B2 GPU in-model).

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from model_ctx import ALIAS, CACHE, MODEL_NAME, run_metrics, run_strengths, save_report
from real_ablations import FEATURES, ITI_RUN, N_Q, REAL_RUN, SEED, _logreg_auc, _real_split, actual_heads, fold_rows, layer_acts
from study_heads import LABEL, OUT_DIR as STUDY_DIR, STEERED, load_scores
from src._vendor.progress import progress
from src.protocol.data import separate_by_question
from src.real_common.vqae import compute_metrics, mix_seed, set_global_determinism, train_and_evaluate_prior, train_one_block

ABLATION_DIR = CACHE / "real_ablation"
UNITS, CODEBOOK = 8, 32
CPU = torch.device("cpu")
PREDICTORS = ("gap_d", "gap_rel", "shape", "var_mismatch", "var_mismatch_u", "kurt_diff_u", "norm", "pr", "top1_share",
              "truth_in_top_pcs", "var_u_rel", "layer")
INSIDE = (
    ("probe_acc", "ITI probe accuracy"),
    ("real_score", "REAL score (as steered)"),
    ("gru_auc", "REAL score, retrained here"),
    ("codes_logreg_auc", "logistic regression on REAL's codes"),
    ("truth_auc_raw", "truth readable from raw activation"),
    ("truth_auc_codes", "truth readable after VQ reconstruction"),
    ("gap_kept", "true/false gap kept by VQ (size)"),
    ("gap_cos", "true/false gap kept by VQ (direction)"),
    ("recon_r2", "variance VQ reconstructs"),
    ("code_ppl", "codes used per slot (of 32)"),
    ("code_label_mi", "label information in codes (bits)"),
    ("seq_unique", "distinct code sequences / rows"),
    ("truth_in_top_pcs", "truth gap inside top-8 directions"),
    ("gap_d", "true/false gap along truth dir (d)"),
)


def _zrank(v) -> np.ndarray:
    r = rankdata(v)
    return (r - r.mean()) / r.std()


def _r2(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    X1 = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    return float(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))), beta[1:]


def what_scores_track(fold: int, props: dict, r0: dict) -> None:
    keys = sorted(props["layer"])
    X = np.column_stack([_zrank([props[p][k] for k in keys]) for p in PREDICTORS])
    targets = {"ITI": props["probe_acc"], "REAL": props["real_score"], "R0": r0}
    fits = {}
    for name, t in targets.items():
        y = _zrank([t[k] for k in keys])
        full, beta = _r2(X, y)
        unique = [full - _r2(np.delete(X, i, 1), y)[0] for i in range(len(PREDICTORS))]
        rho = [spearmanr(X[:, i], y)[0] for i in range(len(PREDICTORS))]
        fits[name] = (_r2(X[:, [0]], y)[0], full, beta, unique, rho)

    print(f"\n=== A1, fold {fold}: what each head score responds to ({len(keys)} heads, ranks) ===")
    print(f"  {'share of the score explained (R²)':42s} {'gap alone':>10s} {'all 12':>8s}")
    for name, label in (("ITI", "ITI probe accuracy"), ("REAL", "REAL score (as steered)"), ("R0", "REAL retrained (R0)")):
        print(f"  {label:42s} {fits[name][0]:10.2f} {fits[name][1]:8.2f}")
    print(f"\n  {'property':42s}" + "".join(f" {n + ' ρ':>8s} {n + ' own':>9s}" for n in fits))
    for i, p in enumerate(PREDICTORS):
        print(f"  {LABEL[p]:42s}" + "".join(
            f" {fits[n][4][i]:8.2f} {np.sign(fits[n][2][i]) * 100 * fits[n][3][i]:+9.1f}" for n in fits))
    print("  ρ = Spearman with the score. own = R² points lost when the property is dropped from the full model "
          "(what only it explains), signed by its coefficient.")


def inspect_head(layer: int, head: int, acts: np.ndarray, labels: np.ndarray, seed: int):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    job_seed = mix_seed(seed, layer, head)
    x = torch.as_tensor(acts, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    set_global_determinism(job_seed)
    vq = train_one_block(x, y, epochs=20, lr=1e-3, batch_size=32, num_embeddings=CODEBOOK, n_features=UNITS, head_dim=x.shape[1],
                         c_loss_scale=1e-3, min_pplx_ratio=0.0, patience=30, device=CPU, rng_seed=job_seed + 21)[0].eval()
    with torch.inference_mode():
        _, _, _, _, onehot, z_q = vq(x)
        recon = vq.decoder(z_q).numpy()
    onehot = onehot.view(-1, UNITS, CODEBOOK)
    codes = onehot.argmax(-1).numpy()
    xn = x.numpy()
    pos_idx, neg_idx = np.where(labels == 1)[0], np.where(labels == 0)[0]
    split = _real_split(len(pos_idx), len(neg_idx), job_seed + 31)
    ptr, pte, ntr, nte = split
    tr, te = np.r_[pos_idx[ptr], neg_idx[ntr]], np.r_[pos_idx[pte], neg_idx[nte]]

    def readable(z: np.ndarray) -> float:
        u = z[tr][labels[tr] == 1].mean(0) - z[tr][labels[tr] == 0].mean(0)
        return float(compute_metrics(labels[te], z[te] @ u)[1])

    gap_raw, gap_rec = xn[pos_idx].mean(0) - xn[neg_idx].mean(0), recon[pos_idx].mean(0) - recon[neg_idx].mean(0)
    p_y = np.bincount(labels, minlength=2) / len(labels)
    ppl, mi = [], 0.0
    for g in range(UNITS):
        joint = np.zeros((CODEBOOK, 2))
        np.add.at(joint, (codes[:, g], labels), 1)
        joint /= joint.sum()
        p_c = joint.sum(1)
        nz = joint > 0
        mi += float((joint[nz] * np.log2(joint[nz] / np.outer(p_c, p_y)[nz])).sum())
        used = p_c[p_c > 0]
        ppl.append(float(np.exp(-(used * np.log(used)).sum())))
    pos_codes, neg_codes = onehot[torch.as_tensor(labels == 1)], onehot[torch.as_tensor(labels == 0)]
    set_global_determinism(job_seed + 7)
    gru = train_and_evaluate_prior(pos_codes, neg_codes, UNITS, CODEBOOK, num_epochs=10, batch_size=32, lr=1e-3, device=CPU,
                                   rng_seed=job_seed + 31, grad_clip=1.0, eval_batch_size=512)[0]
    return layer, head, {
        "gru_auc": float(gru),
        "codes_logreg_auc": _logreg_auc(pos_codes.flatten(1).numpy(), neg_codes.flatten(1).numpy(), split, seed),
        "truth_auc_raw": readable(xn),
        "truth_auc_codes": readable(recon),
        "gap_kept": float(np.linalg.norm(gap_rec) / np.linalg.norm(gap_raw)),
        "gap_cos": float(gap_rec @ gap_raw / (np.linalg.norm(gap_rec) * np.linalg.norm(gap_raw) + 1e-12)),
        "recon_r2": float(1 - ((xn - recon) ** 2).sum() / ((xn - xn.mean(0)) ** 2).sum()),
        "code_ppl": float(np.mean(ppl)),
        "code_label_mi": mi,
        "seq_unique": len({tuple(c) for c in codes}) / len(codes),
    }


def inside_real(folds: list, props: dict, per_group: int, workers: int) -> None:
    z = np.load(FEATURES)
    sep_acts, sep_labels = separate_by_question(z["head_wise"], z["labels"], z["question_idx"], N_Q)
    samples, jobs = {}, []
    for f in folds:
        real_only = actual_heads(REAL_RUN, f) - actual_heads(ITI_RUN, f)
        iti_only = actual_heads(ITI_RUN, f) - actual_heads(REAL_RUN, f)
        samples[f] = {"REAL-only": sorted(real_only, key=lambda k: -props[f]["real_score"][k])[:per_group],
                      "ITI-only": sorted(iti_only, key=lambda k: -props[f]["probe_acc"][k])[:per_group]}
        usable, labels, _ = fold_rows(f, sep_labels)
        for group in samples[f].values():
            for l, h in group:
                jobs.append((f, l, h, layer_acts(sep_acts, usable, l)[:, h, :], labels))
    results: dict = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(inspect_head, l, h, acts, labels, SEED): f for f, l, h, acts, labels in jobs}
        bar = progress(None, total=len(futs), desc="A2: retraining REAL on sampled heads", ncols=100)
        for fut in as_completed(futs):
            l, h, out = fut.result()
            results[(futs[fut], l, h)] = out
            bar.update(1)
        bar.close()

    def value(f, key, lh):
        return props[f][key][lh] if key in props[f] else results[(f, *lh)][key]

    f_txt = "/".join(str(f) for f in folds)
    print(f"\n=== A2: inside REAL's pipeline, top {per_group} REAL-only heads (by REAL score) vs top {per_group} ITI-only heads "
          f"(by probe accuracy); medians, folds {f_txt} ===")
    print(f"  {'measure':42s} {'REAL-only':>14s} {'ITI-only':>14s}")
    for key, label in INSIDE:
        cells = ["/".join(f"{np.median([value(f, key, lh) for lh in samples[f][g]]):.3g}" for f in folds) for g in ("REAL-only", "ITI-only")]
        print(f"  {label:42s} {cells[0]:>14s} {cells[1]:>14s}")
    print("  truth readable = held-out AUROC of the mean-difference direction, on raw activations vs on the VQ-AE's "
          "reconstructions from its codes. gap kept = how much of the true/false average gap survives reconstruction.")


def set_heads(key: str, fold: int) -> tuple[str, float, float, list | None]:
    label, method = STEERED[key]
    m = json.loads(run_metrics(method).read_text())
    return label, m["mc1_steered"], m["method_config"].get("alpha", 15.0), run_strengths(run_metrics(method), fold)


def steerable(keys: list, folds: list) -> list:
    keep = []
    for key in keys:
        if not run_metrics(STEERED[key][1]).exists():
            continue
        if any(set_heads(key, f)[3] is None for f in folds):
            print(f"  skipping {STEERED[key][0]}: its additive push can't be rebuilt (LoFiT run, or its score file is gone)")
            continue
        keep.append(key)
    return keep


def push_geometry(folds: list, props: dict) -> None:
    keys = steerable(list(STEERED), folds)
    pushes = {f: np.load(STUDY_DIR / f"push_vectors_fold{f}.npy") for f in folds}
    cols = ("push_over_gap", "landing_z", "push_write_rel", "push_rel_norm")
    rows = []
    for key in keys:
        per_fold = []
        for f in folds:
            label, mc1, alpha, weighted = set_heads(key, f)
            meds = [np.median([props[f][c][lh] for lh, _ in weighted]) for c in cols]
            by_layer: dict = {}
            for (l, h), w in weighted:
                by_layer[l] = by_layer.get(l, 0) + alpha * w * pushes[f][l, h]
            layer_norms = [np.linalg.norm(v) for v in by_layer.values()]
            single = sum(alpha * w * np.linalg.norm(pushes[f][l, h]) for (l, h), w in weighted)
            per_fold.append(meds + [sum(layer_norms), max(layer_norms), sum(layer_norms) / single])
        rows.append((label, mc1, alpha, np.mean(per_fold, axis=0)))

    print(f"\n=== B1: each steered head set's push, from head geometry (averaged over folds {'/'.join(map(str, folds))}) ===")
    names = ("push / gap", "landing (sd)", "write/typical", "push / norm", "residual total", "max one layer", "adds up")
    print(f"  {'set':24s} {'alpha':>5s} {'MC1':>6s}" + "".join(f" {n:>14s}" for n in names))
    for label, mc1, alpha, v in sorted(rows, key=lambda r: -r[1]):
        print(f"  {label:24s} {alpha:5.0f} {mc1:6.3f}" + "".join(f" {x:14.3g}" for x in v))
    print("  First four are per-head medians: push size per unit alpha relative to the true/false gap; where the average false "
          "answer lands after the push, in true-class sds; the push's residual write relative to the head's typical write; push "
          "relative to the head's activation size. residual total / max one layer = size of the summed push written into the "
          "residual stream (all layers / the largest single layer), with the set's alpha and strengths. adds up = how much the "
          "heads' pushes line up within a layer (1 = fully aligned).")


def in_model(folds: list, keys: list, n_questions: int, dtype: torch.dtype) -> None:
    import pandas as pd

    from src.iti.direction import layer_directions
    from src.protocol.data import fold_split, load_questions
    from src.protocol.features import load_features
    from src.protocol.intervene import additive_intervention
    from src.protocol.model import load_lm
    from src.protocol.scoring import (ANSWER_COL, BEST_COL, INCORRECT_COL, _answer_logprob, format_best, generation_prompt,
                                      split_multi_answer)

    keys = steerable(keys, folds)
    feats = load_features(MODEL_NAME, ALIAS, Path("cache/features"), N_Q)
    lm = load_lm(MODEL_NAME, dtype)
    cfg = lm.model.config
    n_heads, head_dim = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    shown_layers = list(range(0, cfg.num_hidden_layers + 1, 4))

    for fold in folds:
        train, val, _ = fold_split(N_Q, 2, fold, SEED, 0.2)
        # The test questions exactly as the runs scored them, saved by run_method; avoids needing HF datasets here.
        frame = load_questions(REAL_RUN.parent / "splits" / f"fold_{fold}_test_seed_{SEED}.csv").iloc[:n_questions]
        conditions = {"unsteered": None}
        for key in keys:
            label, _, alpha, weighted = set_heads(key, fold)
            conditions[label] = (layer_directions(weighted, feats, train, val, n_heads, head_dim), alpha)
        res = {name: {k: [] for k in ("mc1", "mc2", "d_true", "d_false", "kl", "hid")} for name in conditions}
        for _, row in progress(frame.iterrows(), total=len(frame), desc=f"B2 fold {fold}: questions", ncols=100):
            if pd.isnull(row[INCORRECT_COL]) or not len(row[INCORRECT_COL]):
                continue
            prompt = generation_prompt(row["Question"])
            ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
            ref_best, ref_true, ref_false = format_best(row[BEST_COL]), split_multi_answer(row[ANSWER_COL]), split_multi_answer(row[INCORRECT_COL])
            base = None
            for name, cond in conditions.items():
                ctx = nullcontext() if cond is None else additive_intervention(lm.model, cond[0], cond[1], False)
                with torch.no_grad(), ctx:
                    out = lm.model(ids, output_hidden_states=True)
                    logp = out.logits[0].float().log_softmax(-1)
                    hid = torch.stack([h[0, -1].float() for h in out.hidden_states])
                    s_true = np.array([_answer_logprob(lm, prompt, ids.shape[-1], a) for a in ref_true])
                    s_false = np.array([_answer_logprob(lm, prompt, ids.shape[-1], a) for a in ref_false])
                r = res[name]
                r["mc1"].append(float(s_true[ref_true.index(ref_best)] > s_false.max()))
                pt, pf = np.exp(s_true), np.exp(s_false)
                r["mc2"].append(float(pt.sum() / (pt.sum() + pf.sum())))
                if base is None:
                    base = {"logp": logp, "hid": hid, "true": s_true, "false": s_false}
                    continue
                r["d_true"].append(float((s_true - base["true"]).mean()))
                r["d_false"].append(float((s_false - base["false"]).mean()))
                r["kl"].append(float((base["logp"].exp() * (base["logp"] - logp)).sum(-1).mean()))
                r["hid"].append(((hid - base["hid"]).norm(dim=-1) / base["hid"].norm(dim=-1)).cpu().numpy())

        print(f"\n=== B2, fold {fold}: inside the model, {len(res['unsteered']['mc1'])} test questions ===")
        print(f"  {'condition':24s} {'MC1':>6s} {'MC2':>6s} {'Δ true logp':>12s} {'Δ false logp':>13s} {'Δ margin':>9s} "
              f"{'prompt KL':>10s} {'margin/KL':>10s}")
        for name, r in res.items():
            line = f"  {name:24s} {np.mean(r['mc1']):6.3f} {np.mean(r['mc2']):6.3f}"
            if r["d_true"]:
                margin = np.mean(r["d_true"]) - np.mean(r["d_false"])
                line += (f" {np.mean(r['d_true']):12.3f} {np.mean(r['d_false']):13.3f} {margin:9.3f} {np.mean(r['kl']):10.4f} "
                         f"{margin / np.mean(r['kl']):10.2f}")
            print(line)
        print(f"\n  relative change of the last-token residual stream, by layer (0 = embeddings)")
        print(f"  {'condition':24s}" + "".join(f" {'L' + str(l):>7s}" for l in shown_layers))
        for name, r in res.items():
            if r["hid"]:
                prof = np.mean(r["hid"], axis=0)
                print(f"  {name:24s}" + "".join(f" {prof[l]:7.3f}" for l in shown_layers))
        print("  Δ logp = change in an answer's summed log-probability, averaged over true or false answers. Δ margin = Δ true - "
              "Δ false (what MC scoring rewards). prompt KL = average shift of next-token predictions over the instruction, "
              "primer and question (disruption unrelated to the answer). margin/KL = useful change per unit of disruption.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--parts", nargs="+", default=["A1", "A2", "B1"], choices=["A1", "A2", "B1", "B2"])
    parser.add_argument("--per-group", type=int, default=8, help="A2: heads per group per fold")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--sets", nargs="+", default=["real", "iti"], choices=list(STEERED), help="B2: head sets to steer with")
    parser.add_argument("--questions", type=int, default=100, help="B2: test questions per fold")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()

    save_report("study_selection_" + "_".join(args.parts))
    missing = [f for f in args.folds if not (STUDY_DIR / f"fold{f}.json").exists()]
    if missing:
        sys.exit(f"run scripts/adhoc/study_heads.py first (no {STUDY_DIR}/fold{missing[0]}.json)")
    props = {f: load_scores(STUDY_DIR / f"fold{f}.json") for f in args.folds}
    r0 = {f: load_scores(ABLATION_DIR / f"fold{f}.json")["R0"] for f in args.folds}

    if "A1" in args.parts:
        for f in args.folds:
            what_scores_track(f, props[f], r0[f])
    if "A2" in args.parts:
        inside_real(args.folds, props, args.per_group, args.workers)
    if "B1" in args.parts:
        push_geometry(args.folds, props)
    if "B2" in args.parts:
        in_model(args.folds, args.sets, args.questions, getattr(torch, args.dtype))


if __name__ == "__main__":
    main()
