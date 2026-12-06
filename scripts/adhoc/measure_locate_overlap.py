# One-off measurement behind docs/locate_overlap_analysis.md -- not part of the normal qkv_lens pipeline.
import json

import numpy as np
import torch

from src.qkv_lens.detector_utils import (
    DATA_ROOT, attribution_field, channel_names_for_source, load_detector, variant_dir_name, _normalize,
)
from src.qkv_lens.fold_splits import load_or_compute_folds
from src.qkv_lens.locate import flattened_idx_to_layer_head, per_query_head_scores
from src._vendor.seed import pick_device

MODEL_ALIAS = "qwen2.5_7b_instruct"
DATASET_NAME = "truthfulqa"
N_SAMPLES = 817
NUM_FOLD = 2
NUM_HEADS = 48
ATTRIBUTION_N_EXAMPLES = 100
SEED = 42
SAMPLE_SIZE = 50  # per-question attribution maps computed per fold


def load_examples_with_idx(model_alias, dataset_name, detector, question_idxs, n_examples, seed):
    geom = detector.geometry
    variant = variant_dir_name(
        detector.source, geom.get("pool", "mean"), geom.get("n_segments") or detector.n_segments, model_alias,
    )
    root = DATA_ROOT / dataset_name / model_alias / variant
    manifest_path = root / "manifest.jsonl"
    records = []
    with open(manifest_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    records = [r for r in records if r.get("label", -1) in (0, 1) and r.get("n_tokens", 0) > 0]

    allowed = set(question_idxs)
    held_out = [r for r in records if r["idx"] in allowed]

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(held_out), size=min(n_examples, len(held_out)), replace=False)

    channel_names = channel_names_for_source(detector.source)
    keep_idx = (
        None if detector.keep_channels is None
        else [i for i, p in enumerate(channel_names) if p in detector.keep_channels]
    )

    out = []
    for i in chosen:
        rec = held_out[int(i)]
        arr = np.load(root / rec["dir"] / "tokens.npy")
        field = torch.from_numpy(np.ascontiguousarray(arr)).float()
        field = field[1:]
        field = _normalize(field, detector.stats, channel_names)
        if keep_idx is not None:
            field = field[..., keep_idx]
        images = field.permute(0, 3, 1, 2).contiguous()
        mask = torch.ones(images.shape[0], dtype=torch.bool)
        out.append((int(rec["idx"]), images, mask, int(rec["label"])))
    return out


def top_k_heads(head_scores: np.ndarray, k: int) -> set[tuple[int, int]]:
    n_heads = head_scores.shape[1]
    flat = head_scores.reshape(-1)
    top_idx = np.argsort(flat)[::-1][:k]
    return {flattened_idx_to_layer_head(int(i), n_heads) for i in top_idx}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def main():
    fold_idxs = [np.array(f) for f in load_or_compute_folds(DATASET_NAME, N_SAMPLES, NUM_FOLD)]
    device = pick_device()

    for fold_i in range(NUM_FOLD):
        detector_fold_i = 1 - fold_i
        test_idxs = [int(i) for i in fold_idxs[fold_i]]
        print(f"\n=== FOLD {fold_i} (test questions scored by detector_fold_{detector_fold_i}) ===")

        detector = load_detector(MODEL_ALIAS, DATASET_NAME, fold_i=detector_fold_i, device=device)
        examples = load_examples_with_idx(
            MODEL_ALIAS, DATASET_NAME, detector, test_idxs, ATTRIBUTION_N_EXAMPLES, SEED
        )
        print(f"loaded {len(examples)} held-out examples for this fold")

        per_example_maps = {}
        for idx, images, mask, _label in examples:
            attr = attribution_field(detector, images, mask, token_pool="mean")  # (L, M)
            per_example_maps[idx] = attr.numpy()

        geom_n_heads = detector.geometry.get("n_segments") or detector.n_segments
        stacked = np.stack(list(per_example_maps.values()), axis=0)  # (N, L, M)
        fold_level_scores = stacked.mean(axis=0)  # (L, M) -- what make_locate actually computes (mean/mean)
        fold_level_scores_full = per_query_head_scores(fold_level_scores, geom_n_heads, geom_n_heads)
        fold_top48 = top_k_heads(fold_level_scores_full, NUM_HEADS)
        print(f"fold-level top-{NUM_HEADS} heads (what current LOCATE picks): {sorted(fold_top48)}")

        sample_idxs = list(per_example_maps.keys())[:SAMPLE_SIZE]
        jaccards = []
        recalls = []  # % of fold-level top48 that this question's own top48 also contains
        for idx in sample_idxs:
            q_scores_full = per_query_head_scores(per_example_maps[idx], geom_n_heads, geom_n_heads)
            q_top48 = top_k_heads(q_scores_full, NUM_HEADS)
            j = jaccard(fold_top48, q_top48)
            overlap_count = len(fold_top48 & q_top48)
            jaccards.append(j)
            recalls.append(overlap_count / NUM_HEADS)

        jaccards = np.array(jaccards)
        recalls = np.array(recalls)
        print(f"n questions sampled: {len(sample_idxs)}")
        print(f"Jaccard(fold_top48, question_own_top48): mean={jaccards.mean():.3f} std={jaccards.std():.3f} min={jaccards.min():.3f} max={jaccards.max():.3f}")
        print(f"overlap count (out of {NUM_HEADS}): mean={recalls.mean()*NUM_HEADS:.1f} std={recalls.std()*NUM_HEADS:.1f} min={recalls.min()*NUM_HEADS:.0f} max={recalls.max()*NUM_HEADS:.0f}")
        print(f"% of fold-level heads that also appear in a typical question's own top48: {recalls.mean()*100:.1f}%")

        pairwise_jaccards = []
        for i in range(len(sample_idxs)):
            qi_scores = per_query_head_scores(per_example_maps[sample_idxs[i]], geom_n_heads, geom_n_heads)
            qi_top48 = top_k_heads(qi_scores, NUM_HEADS)
            for j in range(i + 1, len(sample_idxs)):
                qj_scores = per_query_head_scores(per_example_maps[sample_idxs[j]], geom_n_heads, geom_n_heads)
                qj_top48 = top_k_heads(qj_scores, NUM_HEADS)
                pairwise_jaccards.append(jaccard(qi_top48, qj_top48))
        pairwise_jaccards = np.array(pairwise_jaccards)
        print(f"pairwise Jaccard between two DIFFERENT questions' own top48 (n_pairs={len(pairwise_jaccards)}): mean={pairwise_jaccards.mean():.3f} std={pairwise_jaccards.std():.3f}")


if __name__ == "__main__":
    main()
