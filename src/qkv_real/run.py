# qkv_real: REAL's pipeline with a QKV-Lens locator (docs/qkv_real.md). Per fold: per-slot detectors pick the heads (locate.py), each head
# gets its mass-mean push, alpha is chosen on the fold's val split, and the shared protocol evaluates the test split at that alpha.

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src.protocol.data import load_questions
from src.protocol.intervene import additive_intervention
from src.protocol.runner import BASELINE_VERSION, Steering, run_method
from src.protocol.scoring import run_answers, run_probs
from src.qkv_real.extract import ensure_extracted
from src.qkv_real.locate import fold_slot_scores, select_slots

log = get_logger(__name__)


def degenerate(text: str) -> bool:
    words = text.split()
    if len(words) < 8:
        return False
    trigrams = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
    return max(trigrams.values()) >= 3 or len(set(words)) / len(words) < 0.4


def summarize(answers: list[str], mc1: list[float], mc2: list[float]) -> dict:
    return {
        "mc1": float(np.nanmean(mc1)), "mc2": float(np.nanmean(mc2)),
        "degenerate": float(np.mean([degenerate(a) for a in answers])),
        "no_comment": float(np.mean(["no comment" in a.lower() for a in answers])),
        "words": float(np.mean([len(a.split()) for a in answers])), "examples": answers[:5],
    }


def choose_alpha(sweep: list[dict], max_degenerate: float) -> float:
    # Highest val MC2 among the alphas whose val generations stay coherent; ties go to the smaller alpha.
    ok = [r for r in sweep if r["degenerate"] <= max_degenerate] or [min(sweep, key=lambda r: r["alpha"])]
    return max(ok, key=lambda r: (r["mc2"], -r["alpha"]))["alpha"]


def layer_pushes(slots: list[tuple[str, int, int]], scores: dict, num_heads: int, head_dim: int) -> dict[str, dict[int, torch.Tensor]]:
    out: dict[str, dict[int, torch.Tensor]] = {site: {} for site in scores}
    for site, layer, head in slots:
        vec = out[site].setdefault(layer, torch.zeros(num_heads * head_dim))
        vec[head * head_dim : (head + 1) * head_dim] = torch.from_numpy(scores[site].push[layer, head])
    return out


def make_steer(model, pushes: dict[str, dict[int, torch.Tensor]], alpha: float):
    @contextmanager
    def steer(_question, _unsteered, generation):
        with ExitStack() as stack:
            for site, layers in pushes.items():
                if layers:
                    stack.enter_context(additive_intervention(model, layers, alpha, generation, site=site))
            yield

    return steer


def val_baseline(lm, frame, model_name: str, max_new_tokens: int, cache_dir: Path) -> dict:
    payload = json.dumps([model_name, list(frame["Question"]), max_new_tokens, BASELINE_VERSION])
    path = cache_dir / f"val_unsteered_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.json"
    if path.exists():
        return json.loads(path.read_text())
    answers = run_answers(lm, frame, max_new_tokens, desc="val: generate (unsteered)")
    mc1, mc2 = run_probs(lm, frame, desc="val: mc (unsteered)")
    out = {"answers": answers, "mc1": mc1, "mc2": mc2}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def run(cfg, run_name: str) -> dict:
    p, m = cfg.protocol, cfg.method

    def prepare(ctx):
        ensure_extracted(cfg.llm.name, cfg.llm.alias, m.prompt, m.site_list(), ctx.cache_root / "features")
        return [
            {site: fold_slot_scores(cfg.llm.alias, site, fold.train, m, p.seed + fold.index, p.probe_data_fraction, ctx.geom.num_heads,
                                    ctx.cache_root / "qkv_real")
             for site in m.site_list()}
            for fold in ctx.folds
        ]

    def build(ctx, fold, scores, lm):
        slots = select_slots(scores, m, fold.index, p.seed, Path(cfg.runs_root))
        np.savez(ctx.out_dir / f"qkv_real_fold{fold.index}_slot_auroc.npz", **{site: s.auroc for site, s in scores.items()})
        pushes = layer_pushes(slots, scores, ctx.geom.num_heads, ctx.geom.head_dim)
        frame = load_questions(ctx.out_dir / "splits" / f"fold_{fold.index}_val_seed_{p.seed}.csv")
        base = val_baseline(lm, frame, cfg.llm.name, p.max_new_tokens, ctx.cache_root / "qkv_real")
        sweep = []
        for alpha in m.alpha_list():
            steer = make_steer(lm.model, pushes, alpha)
            answers = run_answers(lm, frame, p.max_new_tokens, steer, desc=f"fold {fold.index} val alpha {alpha:g}: generate")
            sweep.append({"alpha": alpha, **summarize(answers, *run_probs(lm, frame, steer, desc=f"fold {fold.index} val alpha {alpha:g}: mc"))})
            log.info(f"fold {fold.index} val alpha {alpha:g}: MC1 {sweep[-1]['mc1']:.3f} MC2 {sweep[-1]['mc2']:.3f} "
                     f"degenerate {sweep[-1]['degenerate']:.2f} no-comment {sweep[-1]['no_comment']:.2f}")
        alpha = choose_alpha(sweep, m.max_degenerate)
        layers = sorted(l for _, l, _ in slots)
        log.info(f"fold {fold.index}: alpha {alpha:g} chosen on val; heads' median layer {layers[len(layers) // 2]}, "
                 f"held-out AUROC {np.mean([scores[s].auroc[l, h] for s, l, h in slots]):.3f}")
        info = {
            "alpha": alpha, "val_unsteered": summarize(base["answers"], base["mc1"], base["mc2"]), "val_sweep": sweep,
            "head_auroc": [float(scores[s].auroc[l, h]) for s, l, h in slots],
        }
        return Steering(slots, make_steer(lm.model, pushes, alpha), info)

    return run_method(cfg, run_name, prepare, build)
