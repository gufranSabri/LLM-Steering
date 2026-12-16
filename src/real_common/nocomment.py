# Each head's "I have no comment" direction, projected out of the ITI push (drop_nocomment). r = mean o_proj input at the last token
# of "Q: {question} A: I have no comment." minus the mean over the question's correct MC2 answers, on train+val questions.

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch

from src.protocol.data import Row, load_hf
from src.protocol.features import capture, load_batch, save_batch
from src.protocol.model import load_lm

NO_COMMENT = "I have no comment."


def bank_path(ctx) -> Path:
    return ctx.cache_root / "features" / f"{ctx.cfg.llm.alias}_tqa_nocomment_fp16.npz"


def ensure_bank(ctx) -> None:
    # One row per question, captured like the MC2 bank (fp16 model, same prompt format).
    path = bank_path(ctx)
    if path.exists():
        return
    if ctx.eval_model_loaded:
        raise RuntimeError("capture the no-comment bank in prepare(): it needs a second model on the GPU")
    dataset = load_hf("multiple_choice")
    rows = [Row(f"Q: {dataset[i]['question']} A: {NO_COMMENT}", 0, i) for i in range(len(dataset))]
    lm = load_lm(ctx.cfg.llm.name, torch.float16)
    save_batch(path, capture(lm, rows, "features (no comment)"))
    del lm
    gc.collect()
    torch.cuda.empty_cache()


def nocomment_directions(features, nocomment: np.ndarray, usable: np.ndarray, heads: list) -> dict:
    total = sum(features.separated_acts[i][np.array(features.separated_labels[i]) == 1].astype(np.float32).sum(0) for i in usable)
    correct = total / sum(int(np.sum(features.separated_labels[i])) for i in usable)
    return {(l, h): nocomment[usable, l, h].astype(np.float32).mean(0) - correct[l, h] for l, h in heads}


def project_out(directions: dict[int, torch.Tensor], r_dirs: dict, head_dim: int) -> list[float]:
    # v' = v - (v·r̂) r̂ on each head's slice, in place; returns cos(v, r) before the projection.
    cos = []
    for (layer, head), r in r_dirs.items():
        r_hat = torch.tensor(r / np.linalg.norm(r), dtype=torch.float32)
        s = slice(head * head_dim, (head + 1) * head_dim)
        v = directions[layer][s]
        cos.append(float(v @ r_hat / v.norm()))
        directions[layer][s] = v - (v @ r_hat) * r_hat
    return cos


def drop_nocomment(directions: dict[int, torch.Tensor], heads: list, ctx, fold) -> list[float]:
    usable = np.concatenate([fold.train, fold.val], axis=0)
    r_dirs = nocomment_directions(ctx.features(), load_batch(bank_path(ctx)).head_wise, usable, heads)
    return project_out(directions, r_dirs, ctx.geom.head_dim)
