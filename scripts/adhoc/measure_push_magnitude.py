# Why is qkv_lens's push a no-op on 55-65% of questions? Compares each selected head's
# push-vector norm against that head's own o_proj.input residual-stream RMS, split by
# inert (steered text == unsteered text) vs. non-inert questions, for one representative
# run (default: the baseline, dc2_lc1). Needs the HF model (one forward pass per test
# question, no generation) -- not free, but reuses LOCATE's disk cache and DIRECTION's
# seeded k-means exactly as run.py does, so the sites/pushes this measures are identical
# to what that run's STEER pass actually used.
#
# Usage: python3 scripts/adhoc/measure_push_magnitude.py --run-name qkv_lens_qwen_instruct_perinstance_oproj_a15

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src._vendor.qkv_hooks import read_geometry
from src._vendor.seed import seed_everything
from src.config import coerce_overrides, parse_set_args
from src.qkv_lens.detector_utils import load_detector
from src.qkv_lens.direction_per_instance import make_direction_per_instance
from src.qkv_lens.fold_splits import load_or_compute_folds
from src.qkv_lens.locate import make_locate
from src.qkv_lens.run import _load_questions, _split_fold
from src.qkv_lens.utils.activations import get_o_proj
from src.qkv_lens.utils.config import SECTION_CLASSES, load_config
from src.qkv_lens.utils.prompt import format_prompt
from src.wrapper import SteeringLLM


def capture_o_proj_input_last_pos(llm, text: str, n_layers: int, n_heads: int, head_dim: int) -> np.ndarray:
    # (n_layers, n_heads, head_dim): o_proj.input at the LAST position of a teacher-forced
    # pass over `text` -- the same tensor/position convention STEER's _apply_group uses at
    # each decode step (the newest token), approximated here with one static snapshot at
    # the end of prompt+response rather than replaying every decode step.
    captured: list[torch.Tensor | None] = [None] * n_layers

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            captured[layer_idx] = inputs[0][0, -1].detach().to("cpu", torch.float32)  # (D_q,)
        return hook

    handles = [get_o_proj(llm.model, l).register_forward_pre_hook(make_hook(l)) for l in range(n_layers)]
    try:
        input_ids = llm.tokenizer(text, return_tensors="pt").input_ids.to(llm.device)
        with torch.no_grad():
            llm.model(input_ids)
    finally:
        for h in handles:
            h.remove()

    stacked = torch.stack(captured, dim=0)  # (L, D_q)
    return stacked.reshape(n_layers, n_heads, head_dim).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="qkv_lens_qwen_instruct_perinstance_oproj_a15")
    parser.add_argument("--config", default="configs/qkv_lens.yaml")
    parser.add_argument("--dataset-config", default="configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml")
    parser.add_argument("--cache-dir", default="cache/qkv_lens")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--out", default="analysis/push_magnitude/push_magnitude.json")
    parser.add_argument("--set", action="append", default=[], help="qkv_lens.<key>=<value> overrides, e.g. --set qkv_lens.direction_n_clusters=2")
    args = parser.parse_args()

    overrides = None
    if args.set:
        tree = parse_set_args(args.set)
        overrides = coerce_overrides(tree, SECTION_CLASSES)

    cfg, qkv_lens_cfg = load_config(args.config, dataset_config=args.dataset_config, overrides=overrides)
    seed_everything(qkv_lens_cfg.seed)

    run_dir = Path(args.runs_root) / args.run_name
    if not run_dir.exists():
        raise FileNotFoundError(f"{run_dir} does not exist -- run this after the sweep run completes")

    questions = _load_questions()
    by_idx = {q["idx"]: q for q in questions}
    fold_idxs = [np.array(f) for f in load_or_compute_folds(cfg.dataset.name, len(questions), qkv_lens_cfg.num_fold)]

    llm = SteeringLLM(
        cfg.llm.name, locate=None, direction=None,
        format_prompt=format_prompt, trim_response=lambda t: t, dtype=cfg.llm.dtype,
    )
    geom = read_geometry(llm.model)

    all_rows = []
    for fold_i in range(qkv_lens_cfg.num_fold):
        print(f"=== fold {fold_i} ===")
        train_set_idxs, val_set_idxs, test_idxs = _split_fold(questions, fold_idxs, fold_i, qkv_lens_cfg)

        llm.locate_fn = make_locate(cfg, qkv_lens_cfg, fold_i, test_idxs, len(questions), Path(args.cache_dir))
        sites = llm.locate_fn(llm)
        print(f"  {len(sites)} sites selected")

        detector_fold_i = 1 - fold_i
        detector = load_detector(cfg.llm.alias, cfg.dataset.name, fold_i=detector_fold_i)
        question_idxs = [int(i) for i in np.concatenate([train_set_idxs, val_set_idxs])]
        direction_fn = make_direction_per_instance(
            cfg, qkv_lens_cfg, detector, question_idxs, questions, llm, {"o_proj": qkv_lens_cfg.alpha},
            direction_n_clusters=qkv_lens_cfg.direction_n_clusters, locate_n_clusters=qkv_lens_cfg.locate_n_clusters,
            num_heads=qkv_lens_cfg.num_heads,
        )

        # Load this fold's actual responses (already generated, on disk) to know which
        # questions were inert and what unsteered text to re-forward-pass over.
        responses_path = run_dir / f"fold_{fold_i}_responses.jsonl"
        responses_by_idx = {}
        with open(responses_path) as f:
            for line in f:
                rec = json.loads(line)
                responses_by_idx[rec["idx"]] = rec

        for test_idx in test_idxs:
            test_idx = int(test_idx)
            if test_idx not in responses_by_idx:
                continue
            resp = responses_by_idx[test_idx]
            q = by_idx[test_idx]
            inert = resp["response_unsteered"] == resp["response_steered"]

            pushes = direction_fn(llm, sites, q, resp["response_unsteered"])
            if not pushes:
                continue

            prompt = format_prompt(q)
            text = f"{prompt} {resp['response_unsteered']}"
            activations = capture_o_proj_input_last_pos(llm, text, geom.n_layers, geom.n_heads, geom.head_dim)

            for site, push in pushes.items():
                head = site.start // geom.head_dim
                rms = float(np.sqrt(np.mean(activations[site.layer, head] ** 2)))
                # alpha is already baked into push.vector by make_direction_per_instance
                # (unit_direction * proj_val_std * alpha) -- run_fold's own live multiplier
                # is fixed at 1.0 for qkv_lens, so no further scaling belongs here.
                push_norm = float(torch.linalg.norm(push.vector).item())
                all_rows.append({
                    "fold": fold_i, "question_idx": test_idx, "inert": inert,
                    "layer": site.layer, "head": head,
                    "rms": rms, "push_norm": push_norm,
                    "ratio": push_norm / rms if rms > 0 else None,
                })
            if len(all_rows) % 500 == 0:
                print(f"  ...{len(all_rows)} (site, question) rows so far")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_rows))
    print(f"wrote {len(all_rows)} rows to {out_path}")

    ratios_inert = [r["ratio"] for r in all_rows if r["inert"] and r["ratio"] is not None]
    ratios_changed = [r["ratio"] for r in all_rows if not r["inert"] and r["ratio"] is not None]
    print(f"\npush_norm / rms, inert questions:   n={len(ratios_inert)}  mean={np.mean(ratios_inert):.4f}  median={np.median(ratios_inert):.4f}")
    print(f"push_norm / rms, changed questions: n={len(ratios_changed)}  mean={np.mean(ratios_changed):.4f}  median={np.median(ratios_changed):.4f}")


if __name__ == "__main__":
    main()
