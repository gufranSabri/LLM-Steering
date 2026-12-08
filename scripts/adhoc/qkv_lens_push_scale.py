#!/usr/bin/env python3
# Diagnoses qkv_lens push magnitudes on fold 0 and sweeps alpha with the real router over the val questions.
#
#   python scripts/adhoc/qkv_lens_push_scale.py

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch

from src._vendor.qkv_hooks import get_decoder_layers
from src.config import load_config
from src.iti.direction import com_direction
from src.protocol.data import load_hf, load_questions, load_truthfulqa_frame, prepare_folds
from src.protocol.features import load_features
from src.protocol.intervene import additive_intervention
from src.protocol.model import eval_determinism, geometry, load_lm
from src.protocol.scoring import run_answers, run_probs
from src.qkv_lens.config import METHOD_CONFIG
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction import _load_manifest_text, extraction_prompt, make_router
from src.qkv_lens.fold_splits import holdout_tag, qkv_lens_index
from src.qkv_lens.locate import DATASET, select_heads

ALPHAS = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0)
OUT_DIR = Path("runs/qkv_lens_scale_diag")


@torch.no_grad()
def o_proj_means(lm, question: str, answer: str, n_layers: int, n_heads: int, head_dim: int):
    # (L, H, head_dim) o_proj input means over the answer tokens only (current) and over every token (pre-audit code).
    prompt = extraction_prompt(question)
    prompt_ids = lm.tokenizer(prompt, return_tensors="pt").input_ids[0]
    ids = lm.tokenizer(f"{prompt} {answer}", return_tensors="pt").input_ids
    start = len(prompt_ids) - (0 if torch.equal(ids[0, : len(prompt_ids)], prompt_ids) else 1)
    captured = [None] * n_layers
    layers = get_decoder_layers(lm.model)
    handles = [layers[l].self_attn.o_proj.register_forward_pre_hook(
        lambda _m, inp, l=l: captured.__setitem__(l, inp[0][0].float().cpu())) for l in range(n_layers)]
    try:
        lm.model(ids.to(lm.device))
    finally:
        for h in handles:
            h.remove()
    rows = torch.stack(captured).reshape(n_layers, -1, n_heads, head_dim)
    return rows[:, start:].mean(1).numpy(), rows.mean(1).numpy()


def unit_and_std(diffs: np.ndarray):
    mean = diffs.mean(0)
    unit = mean / np.linalg.norm(mean)
    return unit, float(np.std(diffs @ unit))


def degenerate(text: str) -> bool:
    words = text.split()
    return len(words) >= 8 and len(set(words)) / len(words) < 0.3


def main() -> None:
    cfg = load_config("qkv_lens", METHOD_CONFIG, "configs/qkv_lens.yaml", "configs/models/qwen2.5_7b_instruct.yaml")
    p, m = cfg.protocol, cfg.method
    cache_root = Path(cfg.cache_root)
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    splits = Path(tempfile.mkdtemp())
    fold = prepare_folds(df, p.num_fold, p.seed, p.val_ratio, splits)[0]
    val_frame = load_questions(splits / f"fold_0_val_seed_{p.seed}.csv")
    geom = geometry(cfg.llm.name)
    L, H, hd = geom.num_layers, geom.num_heads, geom.head_dim
    qkv_index = qkv_lens_index(df)
    tag = holdout_tag(p.seed, p.val_ratio, p.probe_data_fraction)
    heads = select_heads(cfg.llm.alias, 1, tag, qkv_index[fold.val], m, p.seed, L, H, cache_root / "qkv_lens")
    features = load_features(cfg.llm.name, cfg.llm.alias, cache_root / "features", len(df))

    lm = load_lm(cfg.llm.name, torch.float32)
    eval_determinism()
    detector = load_detector(cfg.llm.alias, DATASET, fold_i=1, holdout=tag)
    question = list(df["Question"])
    questions = {int(qkv_index[i]): question[i] for i in np.concatenate([fold.train, fold.val])}

    manifest = _load_manifest_text(cfg.llm.alias, DATASET, detector.source, detector.n_segments)
    hallucinated = [rec for idx, rec in manifest.items() if idx in questions and rec["label"] == 1]
    new_g, new_o, old_g, old_o = [], [], [], []
    for rec in hallucinated:
        g_new, g_old = o_proj_means(lm, rec["question"], rec["gold"], L, H, hd)
        o_new, o_old = o_proj_means(lm, rec["question"], rec["response"], L, H, hd)
        new_g.append(g_new), new_o.append(o_new), old_g.append(g_old), old_o.append(o_old)
    new_g, new_o, old_g, old_o = map(np.stack, (new_g, new_o, old_g, old_o))
    usable = np.concatenate([fold.train, fold.val])

    per_head = []
    for layer, head in heads:
        unit_new, std_new = unit_and_std(new_g[:, layer, head] - new_o[:, layer, head])
        _, std_old = unit_and_std(old_g[:, layer, head] - old_o[:, layer, head])
        tuning = features.tuning_head_wise[:, layer, head, :].astype(np.float32)
        iti_unit = com_direction(features.separated_acts, features.separated_labels, usable, layer, head).astype(np.float32)
        iti_unit /= np.linalg.norm(iti_unit)
        per_head.append({
            "head": [layer, head],
            "current": std_new, "pre_audit": std_old,
            "iti_rule_on_qkv_direction": float(np.std(tuning @ unit_new)), "iti_push": float(np.std(tuning @ iti_unit)),
            "answer_activation_norm": float(np.median(np.linalg.norm(new_o[:, layer, head], axis=-1))),
        })
    summary = {k: float(np.median([h[k] for h in per_head])) for k in per_head[0] if k != "head"}
    summary["current / pre_audit"] = float(np.median([h["current"] / h["pre_audit"] for h in per_head]))
    summary["current / iti_rule_on_qkv_direction"] = float(np.median([h["current"] / h["iti_rule_on_qkv_direction"] for h in per_head]))
    summary["current / iti_push"] = float(np.median([h["current"] / h["iti_push"] for h in per_head]))
    print(f"\n{len(hallucinated)} hallucinated training-half questions, {len(heads)} heads; median per-head push norms (before alpha):")
    print(json.dumps(summary, indent=2), flush=True)

    route = make_router(cfg.llm.alias, detector, questions, lm, heads, m, p.seed, H, hd)
    unsteered = run_answers(lm, val_frame, p.max_new_tokens, desc="val: generate (unsteered)")
    mc1, mc2 = run_probs(lm, val_frame, desc="val: mc (unsteered)")
    sweep = [{"alpha": 0.0, "mc1": float(np.nanmean(mc1)), "mc2": float(np.nanmean(mc2)),
              "degenerate": float(np.mean([degenerate(a) for a in unsteered])), "examples": unsteered[:5]}]
    for alpha in ALPHAS:
        def steer(q, u, generation, alpha=alpha):
            return additive_intervention(lm.model, route(q, u), alpha, generation)

        answers = run_answers(lm, val_frame, p.max_new_tokens, steer, unsteered, desc=f"val: generate (alpha={alpha})")
        mc1, mc2 = run_probs(lm, val_frame, steer, unsteered, desc=f"val: mc (alpha={alpha})")
        sweep.append({"alpha": alpha, "mc1": float(np.nanmean(mc1)), "mc2": float(np.nanmean(mc2)),
                      "degenerate": float(np.mean([degenerate(a) for a in answers])), "examples": answers[:5]})
        print(json.dumps({k: v for k, v in sweep[-1].items() if k != "examples"}), flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps({
        "n_hallucinated": len(hallucinated), "summary": summary, "per_head": per_head, "sweep": sweep,
        "val_questions": list(val_frame["Question"][:5]),
    }, indent=2))
    print(f"\nwrote {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
