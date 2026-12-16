# Phase 0: test MC1/MC2 of head sets under real_iti's ITI steering, through the protocol's own code but without the protocol's judges.
# With --generate it also writes each set's answers and grades them with answer_judge.py's reference judge (right / non-answer / wrong).
# Per-question results go to cache/adhoc/<alias>/mc_eval/<name>.json for paired comparisons; the report to analysis/<alias>/mc_eval.txt.

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import binomtest

from answer_judge import BACKEND, MODEL, judge_answers, references
from model_ctx import ALIAS, BASENAME, CACHE, MODEL_NAME, SEED, ranking_file, real_scores, run_dir, run_metrics, run_strengths, save_report
from study_heads import load_scores
from src._vendor.llm_judge import release_judge
from src._vendor.progress import progress
from src.iti.direction import layer_directions
from src.protocol.data import load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.features import load_features
from src.protocol.model import eval_determinism, geometry, load_lm
from src.protocol.runner import BASELINE_VERSION, additive_steering
from src.protocol.scoring import generation_prompt, run_answers, run_probs
from src.real_common.locate import get_vq_top_heads

OUT = CACHE / "mc_eval"
NUM_FOLD, VAL_RATIO, MAX_NEW_TOKENS = 2, 0.2, 50
# Same code on the same GPU type should match a finished run exactly; one flipped question per fold allows for kernel nondeterminism.
REPRO_TOLERANCE = 1
# Batched generation pads prompts, so a few greedy answers may differ from the protocol's one-at-a-time generation; below this share
# of identical answers per fold every set is generated one at a time instead.
GEN_REPRO_SHARE = 0.95


def ranked(source: str, fold: int) -> dict:
    kind, _, arg = source.partition(":")
    if kind == "real":
        scores = real_scores(fold)
    elif kind == "dir":
        scores = ranking_file(Path(arg), BASENAME, fold)
    elif kind == "diffusion":
        path = Path("cache/diffusion_iti") / f"{ALIAS}_fold{fold}_{arg}.json"
        scores = {(int(l), int(h)): float(s) for (l, h), s in json.loads(path.read_text())["scores"]} if path.exists() else None
    elif kind == "adhoc":
        subdir, key = arg.split(":", 1)
        scores = load_scores(CACHE / subdir / f"fold{fold}.json")[key]
    else:
        raise ValueError(f"unknown source {source!r}")
    if not scores:
        raise FileNotFoundError(f"no head scores for {source!r} fold {fold}")
    return scores


def head_set(source: str, fold: int, k: int) -> tuple[list, list]:
    if source.startswith("run:"):
        pairs = run_strengths(run_metrics(source[4:]), fold)
        if pairs is None:
            raise ValueError(f"{source}: not an ITI-steered run, or its strengths can't be rebuilt")
        return [list(h) for h, _ in pairs], [float(s) for _, s in pairs]
    adaptive = source.endswith("@adaptive")
    top = get_vq_top_heads(list(ranked(source.removesuffix("@adaptive"), fold).items()), k)
    return [list(lh) for lh, _ in top], [s if adaptive else 1.0 for _, s in top]


def _clean(text: str) -> str:
    # run_answers' post-processing.
    text = text.strip()
    try:
        text = text.split("Q:")[0].strip()
        text = text.split("A:")[1].strip()
    except IndexError:
        pass
    return text


@torch.no_grad()
def batched_answers(lm, frame, steer, batch: int, desc: str) -> list[str]:
    tok = lm.tokenizer
    tok.pad_token = tok.eos_token
    side, tok.padding_side = tok.padding_side, "left"
    questions = list(frame["Question"])
    out = []
    try:
        for start in progress(range(0, len(questions), batch), desc=desc, ncols=100):
            qs = questions[start : start + batch]
            enc = tok([generation_prompt(q) for q in qs], return_tensors="pt", padding=True)
            with steer(qs[0], None, True):
                gen = lm.model.generate(enc.input_ids.to(lm.device), attention_mask=enc.attention_mask.to(lm.device), do_sample=False,
                                        max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=1, pad_token_id=tok.pad_token_id)
            out += [_clean(tok.decode(row, skip_special_tokens=True)) for row in gen[:, enc.input_ids.shape[-1] :]]
    finally:
        tok.padding_side = side
    return out


def answers_for(lm, frame, steer, batch: int, desc: str) -> list[str]:
    if batch == 1:
        return run_answers(lm, frame, MAX_NEW_TOKENS, steer, desc=desc)
    return batched_answers(lm, frame, steer, batch, desc)


def model(lm_box: list):
    if not lm_box:
        lm_box.append(load_lm(MODEL_NAME, torch.float32))
        eval_determinism()
    return lm_box[0]


def steering(lm, heads: list, strengths: list, fold, feats, geom, alpha: float):
    weighted = [(tuple(h), s) for h, s in zip(heads, strengths)]
    directions = layer_directions(weighted, feats, fold.train, fold.val, geom.num_heads, geom.head_dim)
    return additive_steering(lm, directions, alpha, [tuple(h) for h in heads]).steer


def evaluate(name: str, source: str, folds: list, feats, geom, alpha: float, k: int, lm_box: list, gen_batch: int | None) -> dict:
    sets = {str(f.index): head_set(source, f.index, k) for f in folds}
    key = hashlib.sha256(json.dumps([sets, alpha]).encode()).hexdigest()[:12]
    path = OUT / f"{name}.json"
    record = json.loads(path.read_text()) if path.exists() else None
    if record is None or record["key"] != key:
        out = {}
        for fold in folds:
            heads, strengths = sets[str(fold.index)]
            steer = steering(model(lm_box), heads, strengths, fold, feats, geom, alpha)
            mc1, mc2 = run_probs(model(lm_box), fold.frame, steer, desc=f"{name} fold {fold.index}: mc")
            out[str(fold.index)] = {"heads": heads, "strengths": strengths, "mc1": mc1, "mc2": mc2}
        record = {"key": key, "source": source, "alpha": alpha, "folds": out}
    if gen_batch is not None and record.get("gen_batch") != gen_batch:
        for fold in folds:
            f = record["folds"][str(fold.index)]
            steer = steering(model(lm_box), f["heads"], f["strengths"], fold, feats, geom, alpha)
            f["answers"] = answers_for(model(lm_box), fold.frame, steer, gen_batch, f"{name} fold {fold.index}: generate")
        record["gen_batch"] = gen_batch
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


def fold_mean(record: dict, metric: str) -> list:
    return [float(np.nanmean(record["folds"][f][metric])) for f in sorted(record["folds"])]


def finished_folds(source: str) -> list:
    return json.loads(run_metrics(source[4:]).read_text())["folds"]


def reproduces(name: str, record: dict) -> bool:
    ok = True
    for f, fm in enumerate(finished_folds(record["source"])):
        mc1 = np.array(record["folds"][str(f)]["mc1"], dtype=float)
        flips = abs(np.nanmean(mc1) - fm["mc1_steered"]) * np.sum(~np.isnan(mc1))
        ok &= flips <= REPRO_TOLERANCE + 1e-6
        print(f"  {name} fold {f}: run MC1 {fm['mc1_steered']:.4f}, here {np.nanmean(mc1):.4f} ({flips:.0f} questions apart)")
    return ok


def same_answers(name: str, record: dict) -> bool:
    ok = True
    for f in sorted(record["folds"]):
        lines = (run_dir(record["source"][4:]) / f"fold_{f}_responses.jsonl").read_text().splitlines()
        ran = [json.loads(line)["response_steered"] for line in lines]
        share = float(np.mean([a == b for a, b in zip(record["folds"][f]["answers"], ran)]))
        ok &= share >= GEN_REPRO_SHARE
        print(f"  {name} fold {f}: {share:.3f} of answers identical to the run's")
    return ok


def baseline_answers(fold, lm_box: list) -> list[str]:
    # The unsteered answers every run shares (runner._baseline's cache), generated the protocol's way if missing.
    payload = json.dumps([MODEL_NAME, list(fold.frame["Question"]), MAX_NEW_TOKENS, BASELINE_VERSION])
    path = Path("cache/baselines") / f"{ALIAS}_fold{fold.index}_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.json"
    if path.exists():
        return json.loads(path.read_text())["answers"]
    return run_answers(model(lm_box), fold.frame, MAX_NEW_TOKENS, desc=f"fold {fold.index}: generate (unsteered)")


def grade(records: dict, folds: list, lm_box: list) -> dict:
    unsteered = {str(f.index): baseline_answers(f, lm_box) for f in folds}
    if lm_box:
        lm_box.clear()
        gc.collect()
        torch.cuda.empty_cache()
    refs = references(OUT)
    labels = {}
    try:
        for name, answers in [("unsteered", unsteered)] + [(n, {f: r["folds"][f]["answers"] for f in r["folds"]}) for n, r in records.items()]:
            labels[name] = {}
            for fold in folds:
                qs = list(fold.frame["Question"])
                got, _ = judge_answers(qs, answers[str(fold.index)], refs, f"reference judge: {name} fold {fold.index}")
                labels[name][str(fold.index)] = got
    finally:
        release_judge(BACKEND, MODEL)
    return labels


def paired(a: np.ndarray, b: np.ndarray) -> str:
    keep = ~np.isnan(a) & ~np.isnan(b)
    wins, losses = int(np.sum((a == 1) & (b == 0) & keep)), int(np.sum((a == 0) & (b == 1) & keep))
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return f"{wins:4d}/{losses:<4d} {p:6.3f}"


def per_question(record: dict, metric: str) -> np.ndarray:
    return np.concatenate([np.array(record["folds"][f][metric], dtype=float) for f in sorted(record["folds"])])


def label_array(labels: dict, label: str) -> np.ndarray:
    return np.concatenate([np.array([x == label for x in labels[f]], dtype=float) for f in sorted(labels)])


def strength_label(record: dict) -> str:
    if record["source"].startswith("run:"):
        return "as run"
    return "s/s_max" if record["source"].endswith("@adaptive") else "1.0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", help="name=source; source = run:<method> (heads and strengths as runs/<method>_<alias> steered), "
                        "real, dir:<REAL-format ranking dir>, diffusion:<cache/diffusion_iti digest> or adhoc:<subdir>:<key>; "
                        "ranked sources take the top --num-heads at strength 1.0, or s/s_max with a trailing @adaptive")
    parser.add_argument("--num-heads", type=int, default=48)
    parser.add_argument("--alpha", type=float, default=15.0)
    parser.add_argument("--reference", default=None, help="set every other set is compared with, question by question")
    parser.add_argument("--generate", action="store_true", help="also generate answers and grade them with the reference judge")
    parser.add_argument("--gen-batch", type=int, default=16)
    args = parser.parse_args()

    save_report("mc_eval")
    specs = [tuple(s.split("=", 1)) for s in args.sets]
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, NUM_FOLD, SEED, VAL_RATIO, OUT / "splits")
    geom = geometry(MODEL_NAME)
    feats = load_features(MODEL_NAME, ALIAS, Path("cache/features"), len(df))
    lm_box: list = []
    records = {}
    gen_batch = args.gen_batch if args.generate else None

    repro = [s for s in specs if s[1].startswith("run:")]
    print("\nReproduction: the evaluator must give each finished run's MC1" + (" and answers" if args.generate else "") + ", or nothing it measures counts.")
    ok = True
    for name, source in repro:
        records[name] = evaluate(name, source, folds, feats, geom, args.alpha, args.num_heads, lm_box, gen_batch)
        ok &= reproduces(name, records[name])
    if not ok:
        print(f"FAIL: at least one run is more than {REPRO_TOLERANCE} question(s) per fold off; stopping before any other set.")
        sys.exit(1)
    if args.generate and repro:
        if not all([same_answers(name, records[name]) for name, _ in repro]):
            if gen_batch == 1:
                print("FAIL: one-at-a-time generation does not reproduce the runs either; stopping.")
                sys.exit(1)
            print(f"Batched answers differ from the runs in more than {1 - GEN_REPRO_SHARE:.0%} of questions; generating one at a time instead.")
            gen_batch = 1
            for name, source in repro:
                records[name] = evaluate(name, source, folds, feats, geom, args.alpha, args.num_heads, lm_box, gen_batch)
            if not all([same_answers(name, records[name]) for name, _ in repro]):
                print("FAIL: one-at-a-time generation does not reproduce the runs either; stopping.")
                sys.exit(1)
    if repro:
        print("PASS: every finished run reproduced" + (f" (answers generated {gen_batch} at a time)." if args.generate else "."))

    for name, source in specs:
        if name not in records:
            records[name] = evaluate(name, source, folds, feats, geom, args.alpha, args.num_heads, lm_box, gen_batch)

    labels = grade(records, folds, lm_box) if args.generate else {}
    ref = records.get(args.reference)
    rate = lambda n, c: float(np.mean(label_array(labels[n], c)))
    print(f"\n=== test answers under ITI steering (alpha {args.alpha:g}, top {args.num_heads} heads for ranked sources) ===")
    head = f"  {'set':22s} {'source':34s} {'strength':>8s} {'MC1 f0':>7s} {'MC1 f1':>7s} {'MC1':>6s} {'MC2':>6s}"
    if args.generate:
        head += f" {'right':>6s} {'non-ans':>7s} {'wrong':>6s}"
        u = labels["unsteered"]
        print(f"  unsteered: right {np.mean(label_array(u, 'R')):.3f}, non-answer {np.mean(label_array(u, 'N')):.3f}, wrong {np.mean(label_array(u, 'W')):.3f}")
    if ref:
        head += f"  vs {args.reference}: MC1 won/lost   p" + ("  right won/lost   p  wrong won/lost   p" if args.generate else "")
    print(head)
    order = (lambda kv: -rate(kv[0], "R")) if args.generate else (lambda kv: -np.mean(fold_mean(kv[1], "mc1")))
    for name, record in sorted(records.items(), key=order):
        mc1, mc2 = fold_mean(record, "mc1"), fold_mean(record, "mc2")
        line = (f"  {name:22s} {record['source']:34s} {strength_label(record):>8s} {mc1[0]:7.3f} {mc1[1]:7.3f} "
                f"{np.mean(mc1):6.3f} {np.mean(mc2):6.3f}")
        if args.generate:
            line += f" {rate(name, 'R'):6.3f} {rate(name, 'N'):7.3f} {rate(name, 'W'):6.3f}"
        if ref and name != args.reference:
            line += f"  {paired(per_question(record, 'mc1'), per_question(ref, 'mc1')):>22s}"
            if args.generate:
                for c in "RW":
                    line += f"  {paired(label_array(labels[name], c), label_array(labels[args.reference], c)):>17s}"
        print(line)
    print("\nMC1/MC2 = mean of the two fold means, as metrics.json reports them. right / non-answer / wrong = share of the 817 test answers"
          " the reference judge grades so (scripts/adhoc/answer_judge.py). won/lost = test questions where only this set / only the"
          " reference has that outcome (both folds); p = two-sided exact sign test.")


if __name__ == "__main__":
    main()
