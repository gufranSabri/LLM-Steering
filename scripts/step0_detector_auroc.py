#!/usr/bin/env python3
# Sanity check: is the opposite-fold detector a trustworthy signal on
# steering-time text?
#
# For every row in an existing run's fold_*_responses.jsonl (already has
# response_unsteered + the judge's label_unsteered, so no new generation or
# judging is needed), runs ONE teacher-forced forward pass of
# prompt + response_unsteered through the LLM, captures q_proj's output at
# every position via forward hooks, mean-pools into the detector's own
# (L, M) field shape, normalizes with detector.stats, and scores with the
# opposite-fold detector (fold i's responses use fold (1-i)'s detector --
# same leakage-safe pairing src/qkv_lens/locate.py uses for attribution).
# Reports AUROC of the detector's p(hallucinated) against label_unsteered.
#
#   python scripts/step0_detector_auroc.py --run qkv_lens_qwen_instruct

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from sklearn.metrics import roc_auc_score

from src._vendor.qkv_hooks import get_projection, read_geometry
from src.qkv_lens.detector_utils import _normalize, channel_names_for_source, load_detector


@torch.no_grad()
def capture_teacher_forced(model, tokenizer, prompt: str, response: str, device) -> torch.Tensor:
    # Returns raw Q activations (T, L, D_q) for every token of response,
    # teacher-forced on prompt + response -- not a fresh generation, so this
    # is exactly the text the judge already scored.
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(prompt + response, return_tensors="pt").input_ids.to(device)
    n_prompt = prompt_ids.shape[-1]
    if full_ids.shape[-1] <= n_prompt:
        raise ValueError("response tokenizes to nothing beyond the prompt")

    geom = read_geometry(model)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            captured[layer_idx] = output[0].detach().to("cpu", torch.float32)  # (seq, D_q)
        return hook

    for layer_idx in range(geom.n_layers):
        proj = get_projection(model, layer_idx, "Q")
        handles.append(proj.register_forward_hook(make_hook(layer_idx)))
    try:
        model(full_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Rows n_prompt-1 .. end-2 are the states that PREDICTED each response
    # token (row n_prompt-1 predicts the first response token), matching
    # QKV-Lens's own "row t+1 is generated token t" convention relative to
    # the prompt's last position.
    per_layer = [captured[l][n_prompt - 1 : -1] for l in range(geom.n_layers)]
    return torch.stack(per_layer, dim=1)  # (T, L, D_q)


def pool_mean(raw: torch.Tensor, n_segments: int) -> torch.Tensor:
    d = raw.shape[-1]
    if d % n_segments != 0:
        raise ValueError(f"D={d} not divisible by n_segments={n_segments}")
    seg = d // n_segments
    return raw.reshape(*raw.shape[:-1], n_segments, seg).mean(dim=-1)  # (..., n_segments)


def score_response(model, tokenizer, detector, prompt: str, response: str, device) -> float:
    raw_q = capture_teacher_forced(model, tokenizer, prompt, response, device)  # (T, L, D_q)
    pooled = pool_mean(raw_q, detector.n_segments)  # (T, L, M)
    field = pooled.unsqueeze(-1)  # (T, L, M, 1), Q-only channel axis last like on-disk fields

    channel_names = channel_names_for_source(detector.source)
    field = _normalize(field, detector.stats, channel_names)

    images = field.permute(0, 3, 1, 2).unsqueeze(0).to(device)  # (1, T, C, L, M)
    mask = torch.ones(1, images.shape[1], dtype=torch.bool, device=device)

    logit = detector.model(images, mask)
    return torch.sigmoid(logit).item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run name under runs/, e.g. qkv_lens_qwen_instruct")
    parser.add_argument("--model-alias", default="qwen2.5_7b_instruct")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset-name", default="truthfulqa")
    parser.add_argument("--num-fold", type=int, default=2)
    parser.add_argument("--n-per-fold", type=int, default=None, help="cap responses scored per fold, for a quick check")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device

    run_dir = Path("runs") / args.run
    all_probs, all_labels = [], []

    for fold_i in range(args.num_fold):
        responses_path = run_dir / f"fold_{fold_i}_responses.jsonl"
        if not responses_path.exists():
            raise FileNotFoundError(f"{responses_path} not found")

        detector_fold_i = 1 - fold_i  # opposite fold: never saw fold_i's questions
        detector = load_detector(args.model_alias, args.dataset_name, fold_i=detector_fold_i, device=device)

        rows = []
        with open(responses_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if args.n_per_fold:
            rows = rows[: args.n_per_fold]

        fold_probs, fold_labels = [], []
        for row in rows:
            response = row["response_unsteered"]
            if not response.strip():
                continue
            p = score_response(model, tokenizer, detector, row["prompt"], response, device)
            fold_probs.append(p)
            fold_labels.append(int(row["label_unsteered"]))

        fold_auroc = roc_auc_score(fold_labels, fold_probs)
        print(f"fold {fold_i} (scored by fold{detector_fold_i} detector): n={len(fold_labels)}, AUROC={fold_auroc:.4f}")
        all_probs.extend(fold_probs)
        all_labels.extend(fold_labels)

    overall_auroc = roc_auc_score(all_labels, all_probs)
    print(f"\noverall (both folds pooled): n={len(all_labels)}, AUROC={overall_auroc:.4f}")


if __name__ == "__main__":
    main()
