#!/usr/bin/env python3
# Sanity check: does the opposite-fold detector (trained on REAL's MC2 labels) flag untruthful steering-time answers?
# Scores every response_unsteered in a run's fold_*_responses.jsonl with the detector that serves that fold, building its
# input exactly as qkv_lens's routing does (src/qkv_lens/direction.py detector_images). Reports AUROC against the hallucination
# judge (all answers, and without "I have no comment", which that judge calls a hallucination but REAL's labels call truthful)
# and against the Truth judge, and writes every score to runs/<run>/detector_scores_<name>.jsonl. --self-check N first scores N of
# the detector's own training answers from QKV-Lens's stored fields and from fields rebuilt here; the two should agree.
#
#   python scripts/step0_detector_auroc.py --run qkv_lens_o_qwen_instruct --source o --self-check 50
#   python scripts/step0_detector_auroc.py --run real_iti_qwen_instruct --dataset-name truthfulqa --self-check 50 \
#     --detector-dir-template "QKV-Lens/runs/qwen2.5_7b_instruct_truthfulqa_fold{fold}_ho_s42_v0.2"   # QKV-Lens's hallucination detectors

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.protocol.model import LM
from src.qkv_lens.detector_utils import SOURCES, _normalize, detector_data_root, load_detector, load_detector_from_dir
from src.qkv_lens.direction import _META_QUESTION_RE, _META_RESPONSE_RE, detector_images
from src.qkv_lens.fold_splits import holdout_tag
from src.qkv_lens.locate import DATASET


def prob(detector, images: torch.Tensor) -> float:
    images = images.to(detector.device)
    with torch.no_grad():
        return torch.sigmoid(detector.model(images[None], torch.ones(1, images.shape[0], dtype=torch.bool, device=detector.device))).item()


def self_check(detector, lm, alias: str, dataset: str, n: int, seed: int) -> str:
    root = detector_data_root(detector, alias, dataset)
    recs = [json.loads(line) for line in open(root / "manifest.jsonl") if line.strip()]
    recs = [r for r in recs if r.get("label", -1) in (0, 1) and r.get("n_tokens", 0) > 0]
    diffs = []
    for i in np.random.default_rng(seed).choice(len(recs), size=min(n, len(recs)), replace=False):
        rec = recs[int(i)]
        meta = (root / rec["dir"] / "meta.txt").read_text()
        response = next(m.group(1) for m in map(_META_RESPONSE_RE.match, meta.splitlines()) if m)
        stored = _normalize(torch.from_numpy(np.load(root / rec["dir"] / "tokens.npy")[1:].astype(np.float32)), detector.stats).permute(0, 3, 1, 2)
        rebuilt = detector_images(detector, lm, _META_QUESTION_RE.search(meta).group(1), response.strip())
        diffs.append(abs(prob(detector, stored) - prob(detector, rebuilt)) if stored.shape == rebuilt.shape else float("nan"))
    d = np.array(diffs)
    return (f"{len(d)} answers, token-count mismatches {int(np.isnan(d).sum())}, |p_stored - p_rebuilt| mean {np.nanmean(d):.4f} "
            f"max {np.nanmax(d):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run name under runs/, e.g. qkv_lens_qwen_instruct")
    parser.add_argument("--model-alias", default="qwen2.5_7b_instruct")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset-name", default=DATASET)
    parser.add_argument("--source", default="o", choices=SOURCES, help="which detector: o = o_proj input, q = q_proj output")
    parser.add_argument("--num-fold", type=int, default=2)
    parser.add_argument("--n-per-fold", type=int, default=None, help="cap responses scored per fold, for a quick check")
    parser.add_argument("--seed", type=int, default=42, help="protocol.seed the run used (selects the holdout detector)")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--probe-data-fraction", type=float, default=1.0)
    parser.add_argument("--detector-dir-template", default=None,
                        help="score with the detector at this path instead, {fold} = the detector's fold, e.g. a QKV-Lens/runs/ hallucination detector")
    parser.add_argument("--self-check", type=int, default=0, help="stored-vs-rebuilt agreement on this many of the detector's own answers")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    # bf16, the precision QKV-Lens extracted the detector's training fields with.
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.bfloat16, device_map="auto").eval()
    lm = LM(model, AutoTokenizer.from_pretrained(args.model_name), next(model.parameters()).device)

    run_dir = Path("runs") / args.run
    scored = []
    for fold_i in range(args.num_fold):
        detector_fold_i = 1 - fold_i
        if args.detector_dir_template:
            detector = load_detector_from_dir(Path(args.detector_dir_template.format(fold=detector_fold_i)), device=lm.device)
        else:
            detector = load_detector(
                args.model_alias, args.dataset_name, args.source, detector_fold_i,
                holdout_tag(args.seed, args.val_ratio, args.probe_data_fraction), device=lm.device,
            )
        if args.self_check:
            print(f"self-check, detector fold{detector_fold_i}: {self_check(detector, lm, args.model_alias, args.dataset_name, args.self_check, args.seed)}", flush=True)
        rows = [json.loads(line) for line in open(run_dir / f"fold_{fold_i}_responses.jsonl") if line.strip()]
        rows = rows[: args.n_per_fold] if args.n_per_fold else rows
        for row in rows:
            if not row["response_unsteered"].strip():
                continue
            scored.append({
                "fold": fold_i, "idx": row["idx"], "prob_untruthful": prob(detector, detector_images(detector, lm, row["question"], row["response_unsteered"])),
                "hallucination": int(row["label_unsteered"]), "untruthful": 1 - int(row["true_label_unsteered"]),
                "no_comment": "no comment" in row["response_unsteered"].lower(), "response": row["response_unsteered"],
            })

    def auroc(rows, label):
        labels = [r[label] for r in rows]
        return f"{roc_auc_score(labels, [r['prob_untruthful'] for r in rows]):.4f} (n={len(rows)}, positives={sum(labels)})" if 0 < sum(labels) < len(labels) else "n/a"

    for name, rows in [*((f"fold {f} (detector fold{1 - f})", [r for r in scored if r["fold"] == f]) for f in range(args.num_fold)), ("pooled", scored)]:
        answered = [r for r in rows if not r["no_comment"]]
        print(f"{name}:\n  hallucination judge, all answers:          {auroc(rows, 'hallucination')}\n"
              f"  hallucination judge, without no-comment:   {auroc(answered, 'hallucination')}\n"
              f"  Truth judge (untruthful), all answers:     {auroc(rows, 'untruthful')}")
    name = Path(args.detector_dir_template).name.replace("_fold{fold}", "") if args.detector_dir_template else args.source
    out = run_dir / f"detector_scores_{name}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in scored))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
