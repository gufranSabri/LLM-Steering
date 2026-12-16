# The model the adhoc analyses run on (env MODEL_CONFIG=configs/models/<model>.yaml) and every path that depends on it.

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.real_common.config import RealRankingConfig
from src.real_common.locate import RELEASED_DIR, load_rankings, ranking_stem

MODEL_CONFIG = Path(os.environ.get("MODEL_CONFIG", "configs/models/qwen2.5_7b_instruct.yaml"))
_LLM = yaml.safe_load(MODEL_CONFIG.read_text())["llm"]
MODEL_NAME, ALIAS = _LLM["name"], _LLM["alias"]
BASENAME = MODEL_NAME.split("/")[-1]
# Qwen's runs were named before this module existed; every other model's runs end in its alias.
RUN_TAG = {"qwen2.5_7b_instruct": "qwen_instruct"}.get(ALIAS, ALIAS)
RELEASED_NAME = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
    "meta-llama/Llama-2-7b-hf": "llama2_7B",
    "meta-llama/Llama-2-7b-chat-hf": "llama2-chat-7B",
    "meta-llama/Llama-2-13b-chat-hf": "Llama-2-13b-chat-hf",
}.get(MODEL_NAME)

FEATURES = Path(f"cache/features/{ALIAS}_tqa_mc2_fp16.npz")
TUNING = Path(f"cache/features/{ALIAS}_tqa_gen_end_q_fp16.npz")
CACHE = Path("cache/adhoc") / ALIAS
HEAD_SETS = Path("cache/head_sets") / ALIAS
REPORTS = Path("analysis") / ALIAS
REAL_SORTED = Path("cache/real_head_sorted")
SEED = 42


def run_dir(method: str) -> Path:
    return Path("runs") / f"{method}_{RUN_TAG}"


def run_metrics(method: str) -> Path:
    return run_dir(method) / "metrics.json"


REAL_RUN, ITI_RUN = run_metrics("real_iti"), run_metrics("iti")


def mc1(method: str) -> str:
    path = run_metrics(method)
    return f"MC1 {json.loads(path.read_text())['mc1_steered']:.3f}" if path.exists() else "not steered"


def ranking_file(directory: Path, model_name: str, fold: int) -> dict | None:
    rows = load_rankings(directory, ranking_stem(model_name, fold, SEED, RealRankingConfig(), 1.0))
    return {(int(r[0][0]), int(r[0][1])): float(r[1]) for r in rows} if rows else None


def real_scores(fold: int) -> dict:
    # The ranking the default real_iti run steers with: trained here into cache/real_head_sorted, else REAL's released file.
    scores = ranking_file(REAL_SORTED, BASENAME, fold)
    if scores is None and RELEASED_NAME:
        scores = ranking_file(RELEASED_DIR, RELEASED_NAME, fold)
    if scores is None:
        raise FileNotFoundError(f"no REAL ranking for {BASENAME} fold {fold} in {REAL_SORTED} or {RELEASED_DIR}; run real_iti first")
    return scores


def released_scores(fold: int) -> dict | None:
    return ranking_file(RELEASED_DIR, RELEASED_NAME, fold) if RELEASED_NAME else None


def run_strengths(path: Path, fold: int) -> list | None:
    # The (head, strength) pairs a run steered with; strength is s/s_max of the ranking it loaded when adaptive_strength is on.
    m = json.loads(path.read_text())
    heads = [tuple(h) for h in m["folds"][fold]["heads"]]
    cfg = m["method_config"]
    if cfg.get("steer", "iti") != "iti" or "dpo_beta" in cfg and "alpha" not in cfg:
        return None
    logged = m["folds"][fold].get("method_info", {}).get("strengths")
    if logged is not None:
        return list(zip(heads, logged))
    if not cfg.get("adaptive_strength", False):
        return [(h, 1.0) for h in heads]
    if cfg.get("head_scores"):
        # Runs from before the head_scores option was removed; their scores file may have moved since.
        path = Path(cfg["head_scores"].format(fold=fold))
        if not path.exists():
            return None
        scores = {tuple(map(int, k.split(","))): s for k, s in json.loads(path.read_text())[cfg["head_scores_key"]].items()}
    else:
        directory = Path(cfg["head_sorted_dir"]) if cfg.get("head_sorted_dir") else REAL_SORTED
        scores = ranking_file(directory, cfg.get("ranking_model_name") or BASENAME, fold)
        if scores is None and directory == REAL_SORTED:
            scores = real_scores(fold)
    top = max(scores[h] for h in heads)
    return [(h, scores[h] / top) for h in heads]


def write_head_set(name: str, fold_scores: dict) -> Path:
    # fold -> {(layer, head): score}, saved as REAL ranking files; zero scores are never picked, like collapsed heads in REAL.
    out = HEAD_SETS / name
    out.mkdir(parents=True, exist_ok=True)
    for fold, scores in fold_scores.items():
        stem = ranking_stem(BASENAME, fold, SEED, RealRankingConfig(), 1.0)
        for old in out.glob(f"{stem}_*.npy"):
            old.unlink()
        rows = [((int(l), int(h)), float(s)) for (l, h), s in sorted(scores.items())]
        np.save(out / f"{stem}_{len(rows)}.npy", np.array(rows, dtype=object))
    return out


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for stream in self.streams:
            stream.write(s)
            stream.flush()
        return len(s)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def save_report(name: str) -> Path:
    # Everything printed from here on also goes to analysis/<alias>/<name>.txt (overwritten on each run).
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{name}.txt"
    sys.stdout = _Tee(sys.__stdout__, open(path, "w", encoding="utf-8"))
    print(f"{name} | model {MODEL_NAME} ({ALIAS}) | {time.strftime('%Y-%m-%d %H:%M')}")
    return path
