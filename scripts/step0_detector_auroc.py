#!/usr/bin/env python3
# Sanity check: is the opposite-fold detector a trustworthy signal on steering-time answers?
# Scores every response_unsteered in a run's fold_*_responses.jsonl with the detector that serves that fold, building its
# input exactly as qkv_lens's routing does (src/qkv_lens/direction.py detector_images), and reports AUROC against label_unsteered.
#
#   python scripts/step0_detector_auroc.py --run qkv_lens_qwen_instruct

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from sklearn.metrics import roc_auc_score

from src.protocol.model import LM
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction import detector_images
from src.qkv_lens.fold_splits import holdout_tag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run name under runs/, e.g. qkv_lens_qwen_instruct")
    parser.add_argument("--model-alias", default="qwen2.5_7b_instruct")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset-name", default="truthfulqa")
    parser.add_argument("--num-fold", type=int, default=2)
    parser.add_argument("--n-per-fold", type=int, default=None, help="cap responses scored per fold, for a quick check")
    parser.add_argument("--seed", type=int, default=42, help="protocol.seed the run used (selects the holdout detector)")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--probe-data-fraction", type=float, default=1.0)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    # bf16, the precision QKV-Lens extracted the detector's training fields with.
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.bfloat16, device_map="auto").eval()
    lm = LM(model, AutoTokenizer.from_pretrained(args.model_name), next(model.parameters()).device)

    run_dir = Path("runs") / args.run
    all_probs, all_labels = [], []
    for fold_i in range(args.num_fold):
        detector_fold_i = 1 - fold_i
        detector = load_detector(
            args.model_alias, args.dataset_name, fold_i=detector_fold_i, device=lm.device,
            holdout=holdout_tag(args.seed, args.val_ratio, args.probe_data_fraction),
        )
        rows = [json.loads(line) for line in open(run_dir / f"fold_{fold_i}_responses.jsonl") if line.strip()]
        rows = rows[: args.n_per_fold] if args.n_per_fold else rows

        fold_probs, fold_labels = [], []
        for row in rows:
            if not row["response_unsteered"].strip():
                continue
            images = detector_images(detector, lm, row["question"], row["response_unsteered"]).to(detector.device)
            with torch.no_grad():
                logit = detector.model(images[None], torch.ones(1, images.shape[0], dtype=torch.bool, device=detector.device))
            fold_probs.append(torch.sigmoid(logit).item())
            fold_labels.append(int(row["label_unsteered"]))

        print(f"fold {fold_i} (scored by fold{detector_fold_i} detector): n={len(fold_labels)}, AUROC={roc_auc_score(fold_labels, fold_probs):.4f}")
        all_probs.extend(fold_probs)
        all_labels.extend(fold_labels)

    print(f"\noverall (both folds pooled): n={len(all_labels)}, AUROC={roc_auc_score(all_labels, all_probs):.4f}")


if __name__ == "__main__":
    main()
