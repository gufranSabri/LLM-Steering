# Saves analysis scores as REAL ranking files in cache/head_sets/<alias>/<name>, so unchanged real_iti steers with them via head_sorted_dir.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from model_ctx import CACHE, MODEL_NAME, SEED, write_head_set
from real_ablations import TOP_K, spread, top_k
from study_heads import load_scores
from src.protocol.model import geometry


def random_scores(fold: int) -> dict:
    g = geometry(MODEL_NAME)
    rng = np.random.default_rng(SEED + fold)
    return {(l, h): float(rng.random()) for l in range(g.num_layers) for h in range(g.num_heads)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", help="name=<subdir of cache/adhoc/<alias>>:<score key>, or random")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    for spec in args.sets:
        if spec == "random":
            name, scores = "random", {f: random_scores(f) for f in args.folds}
        else:
            name, source = spec.split("=", 1)
            subdir, key = source.split(":", 1)
            scores = {f: load_scores(CACHE / subdir / f"fold{f}.json")[key] for f in args.folds}
        out = write_head_set(name, scores)
        n_layers = max(l for l, _ in scores[args.folds[0]]) + 1
        shape = ", ".join(f"fold {f}: {'%d layers, max %d per layer' % spread(top_k(scores[f]), n_layers)}" for f in args.folds)
        print(f"{name}: {out} (top {TOP_K}: {shape})")


if __name__ == "__main__":
    main()
