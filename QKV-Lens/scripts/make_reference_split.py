#!/usr/bin/env python3
# Computes (and caches) the plain stratified train/val/test split for a
# dataset's own extracted field, WITHOUT training anything -- just the
# make_split() call train.py would otherwise run as a side effect.
#
# Used by qkv_detectors_crossdata.sh to produce a reference TruthfulQA
# split: the 'test' slice (25% by default) is what every cross-dataset
# detector in that comparison is evaluated against (via detector.py test
# --eval-subset), so a TriviaQA-trained and a CoQA-trained detector are
# compared on the EXACT SAME held-out TruthfulQA questions.
#
#   python scripts/make_reference_split.py --config configs/truthfulqa/qwen2.5_7b_instruct.yaml --out runs/_reference_splits/truthfulqa_qwen2.5_7b_instruct_split.json

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.train import load_source
from src.utils.splits import make_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    source = load_source(cfg, cfg.dataset.name, cfg.llm.alias)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_idx, val_idx, test_idx = make_split(
        source.labels, val_fraction=args.val_fraction, test_fraction=args.test_fraction,
        seed=args.seed, cache=out_path,
    )
    print(f"wrote {out_path}: train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)}")


if __name__ == "__main__":
    main()
