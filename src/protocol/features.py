# Feature banks as REAL_ICLR's get_activations.py builds them: fp16 model, last-token o_proj input, stored in fp16.

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.protocol.data import load_hf, mc2_rows, separate_by_question, tuning_rows
from src.protocol.model import load_lm

log = get_logger(__name__)

# get_activations.py runs once per model with its default --seed 42, independent of the evaluation seed.
FEATURE_SEED = 42


@dataclass
class ActivationBatch:
    head_wise: np.ndarray
    question_idx: np.ndarray
    labels: np.ndarray


@dataclass
class Features:
    separated_acts: list
    separated_labels: list
    tuning_head_wise: np.ndarray


def save_batch(path: Path, batch: ActivationBatch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, head_wise=batch.head_wise, question_idx=batch.question_idx, labels=batch.labels)


def load_batch(path: Path) -> ActivationBatch:
    data = np.load(path)
    return ActivationBatch(data["head_wise"], data["question_idx"], data["labels"])


@torch.no_grad()
def capture(lm, rows, desc: str) -> ActivationBatch:
    geom = read_geometry(lm.model)
    captured: list = [None] * geom.n_layers

    def make_hook(layer: int):
        def hook(_module, inputs):
            captured[layer] = inputs[0][0, -1].detach().to("cpu")
        return hook

    layers = get_decoder_layers(lm.model)
    handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(l)) for l in range(geom.n_layers)]
    out = []
    try:
        for row in progress(rows, desc=desc, ncols=100):
            lm.model(lm.tokenizer(row.prompt, return_tensors="pt").input_ids.to(lm.device))
            out.append(torch.stack(captured, dim=0).reshape(geom.n_layers, geom.n_heads, geom.head_dim).numpy())
    finally:
        for h in handles:
            h.remove()
    return ActivationBatch(
        head_wise=np.stack(out, axis=0),
        question_idx=np.array([r.question_idx for r in rows], dtype=np.int64),
        labels=np.array([r.label for r in rows], dtype=np.int64),
    )


def load_features(model_name: str, alias: str, features_dir: Path, n_questions: int) -> Features:
    mc2_path = features_dir / f"{alias}_tqa_mc2_fp16.npz"
    tuning_path = features_dir / f"{alias}_tqa_gen_end_q_fp16.npz"
    missing = [p for p in (mc2_path, tuning_path) if not p.exists()]
    if missing:
        log.info(f"capturing fp16 feature banks: {[p.name for p in missing]}")
        lm = load_lm(model_name, torch.float16)
        if not mc2_path.exists():
            save_batch(mc2_path, capture(lm, mc2_rows(load_hf("multiple_choice")), "features (tqa_mc2)"))
        if not tuning_path.exists():
            save_batch(tuning_path, capture(lm, tuning_rows(load_hf("generation"), FEATURE_SEED), "features (tqa_gen_end_q)"))
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    mc2 = load_batch(mc2_path)
    separated_acts, separated_labels = separate_by_question(mc2.head_wise, mc2.labels, mc2.question_idx, n_questions)
    return Features(separated_acts, separated_labels, load_batch(tuning_path).head_wise)
