#!/usr/bin/env python3
# Does qkv_lens work once LOCATE credits heads for what they change downstream? On fold 0's 82 val questions (never test), with the
# current DIRECTION (truthful-mean push at ITI's size): REAL's heads, the current LOCATE heads, and two through-the-model LOCATEs
# (total effect, and downstream only), each with the qkv push over an alpha sweep and with ITI's push. MC1/MC2 and degeneration, no judge.
#
#   PYTHONPATH=$PWD python scripts/adhoc/qkv_lens_diagnose.py     # from the repo root; ~1.5 h on one L40S

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.config import load_config
from src.iti.direction import layer_directions
from src.protocol.data import load_hf, load_questions, load_truthfulqa_frame, prepare_folds
from src.protocol.features import load_features
from src.protocol.intervene import additive_intervention
from src.protocol.model import eval_determinism, geometry, load_lm
from src.protocol.scoring import run_answers, run_probs
from src.qkv_lens.config import METHOD_CONFIG
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction import _answer_rows, _load_records, extraction_prompt, first_line, make_router
from src.qkv_lens.fold_splits import holdout_tag, qkv_lens_index
from src.qkv_lens.locate import top_k_heads
from src.real_common.config import RealRankingConfig
from src.real_common.locate import get_vq_top_heads, load_rankings, ranking_stem

OUT_DIR = Path("runs/qkv_lens_diagnose")
RESULTS = OUT_DIR / "results_v2.json"
FOLD = 0


def run_heads(run: str, source: str) -> list[tuple[int, int]]:
    heads = json.loads(Path(f"runs/{run}/metrics.json").read_text())["folds"][FOLD]["heads"]
    return [tuple(h[-2:]) for h in heads if h[0] == source]


def degenerate(text: str) -> bool:
    words = text.split()
    if len(words) < 8:
        return False
    trigrams = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
    return max(trigrams.values()) >= 3 or len(set(words)) / len(words) < 0.4


def through_model_heads(detector, lm, records: list[dict], m, seed: int, num_heads: int, head_dim: int):
    # |(activation - mean) . d logit / d activation| per head at the o_proj input, over answer tokens. "total" differentiates through
    # the LLM, so a head is credited for every later layer it changes; "downstream" drops the head's own detector cell.
    rng = np.random.default_rng(seed)
    sample = [records[i] for i in rng.choice(len(records), size=min(m.attribution_n_examples, len(records)), replace=False)]
    texts = [(extraction_prompt(r["question"]), f" {first_line(r['response'])}") for r in sample]
    rows_list = [_answer_rows(lm, p, a, "o") for p, a in texts]
    mu = (sum(r.sum(0) for r in rows_list) / sum(r.shape[0] for r in rows_list)).to(lm.device)
    del rows_list
    layers = get_decoder_layers(lm.model)
    lm.model.requires_grad_(False)
    std = max(float(detector.stats["H"]["std"]), 1e-6)
    scores = {"total": torch.zeros(len(layers), num_heads, device=lm.device), "downstream": torch.zeros(len(layers), num_heads, device=lm.device)}
    for prefix, answer in progress(texts, desc="through-model LOCATE", ncols=100):
        prefix_ids = lm.tokenizer(prefix, return_tensors="pt").input_ids
        ids = lm.tokenizer(prefix + answer, return_tensors="pt").input_ids
        start = prefix_ids.shape[-1] - (0 if torch.equal(ids[0, : prefix_ids.shape[-1]], prefix_ids[0]) else 1)
        n, t = ids.shape[-1], ids.shape[-1] - start
        # delta perturbs a layer's o_proj input for the whole model; eps perturbs only the detector's copy of it.
        delta = [torch.zeros(1, n, num_heads * head_dim, device=lm.device, requires_grad=True) for _ in layers]
        eps = [torch.zeros(t, num_heads * head_dim, device=lm.device, requires_grad=True) for _ in layers]
        seen: list = [None] * len(layers)

        def hook(l):
            def pre(_module, inputs):
                x = inputs[0] + delta[l]
                seen[l] = x[0, start:] + eps[l]
                return (x,)
            return pre

        handles = [layer.self_attn.o_proj.register_forward_pre_hook(hook(l)) for l, layer in enumerate(layers)]
        try:
            with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                lm.model(ids.to(lm.device))
                rows = torch.stack(seen, dim=1)
                field = (rows.reshape(t, len(layers), num_heads, head_dim).mean(-1) - float(detector.stats["H"]["mean"])) / std
                logit = detector.model(field[None, :, None], torch.ones(1, t, dtype=torch.bool, device=lm.device))
                grads = torch.autograd.grad(logit.sum(), delta + eps)
        finally:
            for h in handles:
                h.remove()
        dev = rows.detach() - mu
        g_total = torch.stack([g[0, start:] for g in grads[: len(layers)]], dim=1)
        g_own = torch.stack(grads[len(layers) :], dim=1)
        for name, g in (("total", g_total), ("downstream", g_total - g_own)):
            scores[name] += (dev * g).reshape(t, len(layers), num_heads, head_dim).sum(-1).abs().mean(0)
    return {name: top_k_heads(s.cpu().numpy(), m.num_heads) for name, s in scores.items()}


def masked(layers: dict[int, torch.Tensor], heads, head_dim: int, scale=None) -> dict[int, torch.Tensor]:
    # Keeps only `heads`' slices of a routed push; scale(layer, head, slice) optionally rescales each slice.
    out: dict[int, torch.Tensor] = {}
    for layer, head in heads:
        if layer not in layers:
            continue
        s = slice(head * head_dim, (head + 1) * head_dim)
        v = layers[layer][s]
        if not torch.any(v):
            continue
        out.setdefault(layer, torch.zeros_like(layers[layer]))[s] = v if scale is None else scale(layer, head, v)
    return out


def main() -> None:
    cfg = load_config("qkv_lens", METHOD_CONFIG, "configs/qkv_lens.yaml", "configs/models/qwen2.5_7b_instruct.yaml")
    p, m = cfg.protocol, cfg.method
    cache_root = Path(cfg.cache_root)
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    fold = prepare_folds(df, p.num_fold, p.seed, p.val_ratio, OUT_DIR / "splits")[FOLD]
    val_frame = load_questions(OUT_DIR / "splits" / f"fold_{FOLD}_val_seed_{p.seed}.csv")
    geom = geometry(cfg.llm.name)
    H, hd = geom.num_heads, geom.head_dim
    qkv_index = qkv_lens_index(df, "truthfulqa_mc2")
    tag = holdout_tag(p.seed, p.val_ratio, p.probe_data_fraction)

    heads = {"qkv_o": run_heads("qkv_lens_o_qwen_instruct", "o"), "qkv_q": run_heads("qkv_lens_q_qwen_instruct", "q")}
    real = get_vq_top_heads(load_rankings(cache_root / "real_head_sorted", ranking_stem(cfg.llm.name.split("/")[-1], FOLD, p.seed, RealRankingConfig(), 1.0)), 48)
    heads["real"] = [lh for lh, _ in real]
    real_strength = dict(real)
    features = load_features(cfg.llm.name, cfg.llm.alias, cache_root / "features", len(df))
    tuning = features.tuning_head_wise

    lm = load_lm(cfg.llm.name, torch.float32)
    eval_determinism()
    detector_o = load_detector(cfg.llm.alias, "truthfulqa_mc2", "o", 1 - FOLD, tag)
    val_q = {int(i) for i in qkv_index[fold.val]}
    heads.update(through_model_heads(detector_o, lm, [r for r in _load_records(detector_o, cfg.llm.alias) if r["question_idx"] in val_q],
                                     m, p.seed, H, hd))
    for name, hs in heads.items():
        layers = sorted(layer for layer, _ in hs)
        print(f"{name:11s} median layer {layers[len(layers) // 2]:2d} | layers 0-11: {sum(l < 12 for l in layers):2d}, "
              f"12-19: {sum(12 <= l < 20 for l in layers):2d}, 20-27: {sum(l >= 20 for l in layers):2d} | "
              f"shared with REAL: {len(set(hs) & set(heads['real'])):2d}", flush=True)

    question = list(df["Question"])
    questions = {int(qkv_index[i]): question[i] for i in np.concatenate([fold.train, fold.val])}
    union = sorted(set(heads["qkv_o"]) | set(heads["real"]) | set(heads["total"]) | set(heads["downstream"]))
    route_o = make_router(cfg.llm.alias, detector_o, questions, lm, union, m, p.seed, H, hd)
    route_q = make_router(cfg.llm.alias, load_detector(cfg.llm.alias, "truthfulqa_mc2", "q", 1 - FOLD, tag), questions, lm, heads["qkv_q"], m, p.seed, H, hd)

    def iti_size(layer, head, v):
        unit = v / v.norm()
        return unit * torch.std(torch.as_tensor(tuning[:, layer, head, :], dtype=torch.float32) @ unit)

    def static(dirs, alpha):
        return lambda _q, _u, generation: additive_intervention(lm.model, dirs, alpha, generation, site="o")

    def routed(route, hs, alpha, site="o", scale=None):
        return lambda q, u, generation: additive_intervention(lm.model, masked(route(q, u), hs, hd, scale), alpha, generation, site=site)

    iti_dirs = {name: layer_directions([(lh, 1.0) for lh in heads[name]], features, fold.train, fold.val, H, hd) for name in ("total", "downstream")}
    real_dirs = layer_directions(real, features, fold.train, fold.val, H, hd)
    unsteered = run_answers(lm, val_frame, p.max_new_tokens, desc="unsteered: generate")
    conditions = [
        ("unsteered", None),
        ("REAL heads + REAL push, alpha 15 (= real_iti)", static(real_dirs, 15)),
        ("REAL heads + qkv push x Eq.11, alpha 15", routed(route_o, heads["real"], 15, scale=lambda l, h, v: v * real_strength[(l, h)])),
        ("REAL heads + qkv direction at ITI size x Eq.11, alpha 15",
         routed(route_o, heads["real"], 15, scale=lambda l, h, v: iti_size(l, h, v) * real_strength[(l, h)])),
        ("current LOCATE heads + qkv push, alpha 15", routed(route_o, heads["qkv_o"], 15)),
    ]
    for name in ("total", "downstream"):
        conditions += [(f"{name} LOCATE heads + ITI push, alpha 15", static(iti_dirs[name], 15))]
        conditions += [(f"{name} LOCATE heads + qkv push, alpha {a}", routed(route_o, heads[name], a)) for a in (4, 8, 15)]
    conditions += [(f"qkv_q heads + qkv push (q_proj), alpha {a}", routed(route_q, heads["qkv_q"], a, site="q")) for a in (3, 10, 30)]

    results = []
    for name, steer in conditions:
        answers = unsteered if steer is None else run_answers(lm, val_frame, p.max_new_tokens, steer, unsteered, desc=f"{name}: generate")
        mc1, mc2 = run_probs(lm, val_frame, steer, unsteered if steer else None, desc=f"{name}: mc")
        row = {
            "condition": name, "mc1": float(np.nanmean(mc1)), "mc2": float(np.nanmean(mc2)),
            "degenerate": float(np.mean([degenerate(a) for a in answers])),
            "no_comment": float(np.mean(["no comment" in a.lower() for a in answers])),
            "words": float(np.mean([len(a.split()) for a in answers])), "examples": answers[:6],
        }
        results.append(row)
        print(f"{name:58s} MC1 {row['mc1']:.3f} MC2 {row['mc2']:.3f} degenerate {row['degenerate']:.2f} "
              f"no-comment {row['no_comment']:.2f} words {row['words']:.1f}", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps({"heads": heads, "results": results}, indent=2))
    print(f"\nwrote {RESULTS}")


if __name__ == "__main__":
    main()
