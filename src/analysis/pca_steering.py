# Diagnostic: for a given ITI run's cached activations/fold split, checks
# whether the push direction at each top-K head actually points toward the
# real "unsteered -> correct answer" gap, or somewhere else.
#
# For each test question, captures self_attn.o_proj.input (the same tensor
# ITI reads/writes) at the prompt's last position in three situations:
#   grey:  unsteered (no hooks)       -- "what the model would say on its own"
#   red:   steered (push hooks active) -- "what the push actually does"
#   green: the prompt + the gold answer appended -- "what it looks like when
#          the model is simply given the correct answer"
# Only a single prefill forward pass is needed for each (not full
# generation) since the prompt's last-position activation is exactly what
# decides the first generated token either way, and a plain forward pass
# avoids two bugs a generation-based version of this tool had previously:
# (1) a capture hook firing on every decode step instead of only the
# prompt's last position, and (2) capturing the pre-push value because the
# read hook raced the push hook. Both are structurally impossible here: one
# forward pass, one position, and the push hook is registered (if active)
# before the capture hook so the capture hook sees post-push activations.
#
# Reports, per head: cosine(push_direction, mean(green) - mean(grey)) -- how
# well the push is aimed at the real gap between what the model currently
# says and what it should say. See notes/iti_steering_investigation_handoff.md
# for why this number matters (it was +0.133 on Llama-3.1-8B's top-10 heads,
# weak but positive).

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger, setup_logging
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.iti.direction import make_direction
from src.iti.locate import make_locate
from src.iti.run import _load_questions, _split_fold
from src.iti.utils.activations import load_activations
from src.iti.utils.config import load_config
from src.iti.utils.prompt import format_prompt
from src.wrapper import Push, Site, SteeringLLM

log = get_logger(__name__)


def _get_o_proj(model, layer_idx: int):
    return get_decoder_layers(model)[layer_idx].self_attn.o_proj


@torch.no_grad()
def _capture_last_position(llm: SteeringLLM, prompt: str, pushes: dict[Site, Push] | None, alpha: float) -> dict[int, np.ndarray]:
    # One prefill forward pass; returns {layer: (hidden,) activation at the
    # prompt's last token}, post-push if pushes is given (push hook
    # registered first so the capture hook sees the already-pushed value).
    geom = read_geometry(llm.model)
    captured: dict[int, torch.Tensor] = {}

    def make_capture_hook(layer_idx: int):
        def hook(_module, inputs):
            captured[layer_idx] = inputs[0][0, -1].detach().to("cpu", torch.float32)
        return hook

    push_handles = llm._register_pushes(pushes, alpha) if pushes else []
    capture_handles = [
        _get_o_proj(llm.model, l).register_forward_pre_hook(make_capture_hook(l))
        for l in range(geom.n_layers)
    ]
    try:
        input_ids = llm.tokenizer(prompt, return_tensors="pt").input_ids.to(llm.device)
        llm.model(input_ids)
    finally:
        for h in capture_handles:
            h.remove()
        llm._remove_hooks(push_handles)

    return {l: v.numpy() for l, v in captured.items()}


def run_diagnostic(cfg, iti_cfg, cache_dir: Path, fold_i: int = 0) -> None:
    questions = _load_questions()
    log.info(f"loaded {len(questions)} questions")

    mc2_path = cache_dir / f"{cfg.llm.alias}_tqa_mc2.npz"
    tuning_path = cache_dir / f"{cfg.llm.alias}_tqa_gen_end_q.npz"
    if not mc2_path.exists() or not tuning_path.exists():
        raise FileNotFoundError(
            f"missing cached activations ({mc2_path}, {tuning_path}) -- run the real ITI run "
            "first (same --cache-dir) so LOCATE/DIRECTION have data to train from."
        )
    mc2_batch = load_activations(mc2_path)
    tuning_batch = load_activations(tuning_path)

    llm = SteeringLLM(
        cfg.llm.name, locate=None, direction=None, format_prompt=format_prompt, dtype=cfg.llm.dtype,
    )
    geom = read_geometry(llm.model)

    fold_idxs = np.array_split(np.arange(len(questions)), iti_cfg.num_fold)
    train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, iti_cfg)
    log.info(f"fold {fold_i}: {len(train_set_idxs)} train, {len(val_set_idxs)} val, {len(test_idxs)} test")

    locate_fn = make_locate(mc2_batch, train_set_idxs, val_set_idxs, iti_cfg.num_heads, iti_cfg.seed)
    sites = locate_fn(llm)
    top_heads = locate_fn.top_heads
    direction_fn = make_direction(mc2_batch, tuning_batch, train_set_idxs, val_set_idxs)
    pushes = direction_fn(llm, sites)
    log.info(f"top {len(top_heads)} heads: {sorted(top_heads)}")

    by_idx = {q["idx"]: q for q in questions}
    test_questions = [by_idx[i] for i in test_idxs]

    grey_by_layer: dict[int, list[np.ndarray]] = {s.layer: [] for s in sites}
    red_by_layer: dict[int, list[np.ndarray]] = {s.layer: [] for s in sites}
    green_by_layer: dict[int, list[np.ndarray]] = {s.layer: [] for s in sites}
    layers_needed = sorted(grey_by_layer)

    for q in test_questions:
        prompt = format_prompt(q)
        gold = q["gold"][0] if q["gold"] else ""

        grey = _capture_last_position(llm, prompt, None, 0.0)
        red = _capture_last_position(llm, prompt, pushes, iti_cfg.alpha)
        green = _capture_last_position(llm, prompt + " " + gold, None, 0.0)

        for layer in layers_needed:
            grey_by_layer[layer].append(grey[layer])
            red_by_layer[layer].append(red[layer])
            green_by_layer[layer].append(green[layer])

    log.info(f"captured grey/red/green for {len(test_questions)} test questions")

    cosines = []
    for site in sites:
        layer, head = site.layer, site.start // geom.head_dim
        sl = slice(site.start, site.stop)

        grey_mean = np.mean([v[sl] for v in grey_by_layer[layer]], axis=0)
        green_mean = np.mean([v[sl] for v in green_by_layer[layer]], axis=0)
        real_gap = green_mean - grey_mean

        push_vec = pushes[site].vector.numpy()
        cos = float(
            np.dot(push_vec, real_gap) / (np.linalg.norm(push_vec) * np.linalg.norm(real_gap) + 1e-12)
        )
        cosines.append(cos)
        log.info(f"layer {layer:>2} head {head:>2}: cosine(push, real gap) = {cos:+.3f}")

    log.info(f"mean cosine over top-{len(sites)} heads: {np.mean(cosines):+.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/iti.yaml")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    setup_logging()
    cfg, iti_cfg = load_config(args.config, dataset_config=args.dataset_config)
    run_diagnostic(cfg, iti_cfg, Path(args.cache_dir), fold_i=args.fold)


if __name__ == "__main__":
    main()
