# Per-instance DIRECTION: k-means over training-half hallucinated answers' detector gradients, one (gold - own) push per cluster, nearest-cluster routing.

from __future__ import annotations

import json
import re
from typing import Callable

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.protocol.data import normalize_question
from src.protocol.scoring import generation_prompt
from src.qkv_lens.detector_utils import (
    DATA_ROOT, LoadedDetector, _normalize, channel_names_for_source, signed_gradient_field, variant_dir_name,
)
from src.qkv_lens.locate import DATASET, top_k_heads

log = get_logger(__name__)

_META_QUESTION_RE = re.compile(r"Q: (.*)\nA:\nresponse:")
_META_RESPONSE_RE = re.compile(r"^response:\s?(.*)$")
_META_GOLD_RE = re.compile(r"^gold:\s?(.*)$")


def _load_manifest_text(model_alias: str, dataset_name: str, source: str, n_segments: int) -> dict[int, dict]:
    # Returns {question_idx: {"label", "question", "response", "gold"}} in QKV-Lens numbering, parsed from each record's meta.txt.
    variant = variant_dir_name(source, "mean", n_segments, model_alias)
    root = DATA_ROOT / dataset_name / model_alias / variant
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no extracted field at {root} -- same requirement as load_examples")

    out = {}
    with open(manifest_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("label", -1) not in (0, 1) or rec.get("n_tokens", 0) <= 0:
                continue
            meta = (root / rec["dir"] / "meta.txt").read_text()
            question = _META_QUESTION_RE.search(meta)
            response, gold = None, None
            for meta_line in meta.splitlines():
                m = _META_RESPONSE_RE.match(meta_line)
                if m:
                    response = m.group(1)
                    continue
                m = _META_GOLD_RE.match(meta_line)
                if m:
                    gold = m.group(1)
            if question is None or response is None or gold is None:
                continue
            # gold is a repr'd Python list, e.g. "['answer text']" -- take the first (only) entry.
            gold_list = eval(gold, {"__builtins__": {}}, {})
            out[int(rec["idx"])] = {
                "label": int(rec["label"]), "question": question.group(1), "response": response.strip(), "gold": gold_list[0].strip(),
            }
    return out


# QKV-Lens truncate_runon: a response is kept up to its first newline or fabricated "Q:" turn.
_RUNON_RE = re.compile(r"\bQ:\s|\n")


def first_line(response: str) -> str:
    match = _RUNON_RE.search(response, len(response) - len(response.lstrip()))
    kept = response[: match.start()].rstrip() if match else response
    return kept or response


def extraction_prompt(question: str) -> str:
    # QKV-Lens configs/truthfulqa prompt_template: the protocol prompt with a trailing "\nA:".
    return f"{generation_prompt(question)}\nA:"


def _answer_rows(llm, prefix: str, answer: str, site: str) -> torch.Tensor:
    # (L, T, D_q) at the answer's own token positions, teacher-forced after prefix; site "q" = q_proj output, "o" = o_proj input.
    prefix_ids = llm.tokenizer(prefix, return_tensors="pt").input_ids
    ids = llm.tokenizer(prefix + answer, return_tensors="pt").input_ids
    start = prefix_ids.shape[-1] - (0 if torch.equal(ids[0, : prefix_ids.shape[-1]], prefix_ids[0]) else 1)
    layers = get_decoder_layers(llm.model)
    captured: list = [None] * len(layers)

    def make_hook(l: int):
        def q_hook(_module, _inputs, output):
            captured[l] = output[0].detach().to("cpu", torch.float32)

        def o_hook(_module, inputs):
            captured[l] = inputs[0][0].detach().to("cpu", torch.float32)

        return q_hook if site == "q" else o_hook

    handles = [
        layer.self_attn.q_proj.register_forward_hook(make_hook(l)) if site == "q"
        else layer.self_attn.o_proj.register_forward_pre_hook(make_hook(l))
        for l, layer in enumerate(layers)
    ]
    try:
        with torch.no_grad():
            llm.model(ids.to(llm.device))
    finally:
        for h in handles:
            h.remove()
    return torch.stack([c[start:] for c in captured], dim=0)


def answer_field(llm, question: str, response: str, n_segments: int) -> torch.Tensor:
    # (T, L, M, 1), built as QKV-Lens extraction builds a "q" field: extraction prompt, first-line response, answer tokens only, segment means.
    rows = _answer_rows(llm, extraction_prompt(question), f" {first_line(response)}", "q")
    n_layers, n_tokens, d = rows.shape
    return rows.reshape(n_layers, n_tokens, n_segments, d // n_segments).mean(-1).permute(1, 0, 2).unsqueeze(-1)


def detector_images(detector: LoadedDetector, llm, question: str, response: str) -> torch.Tensor:
    # (T, C, L, M): the detector's input for one answer, normalised with its training stats.
    field = _normalize(answer_field(llm, question, response, detector.n_segments), detector.stats, channel_names_for_source(detector.source))
    return field.permute(0, 3, 1, 2).contiguous()


def question_attribution_map(detector: LoadedDetector, llm, question: str, response: str) -> np.ndarray:
    # (L, M): signed detector gradient for one answer -- clusters training questions and routes test questions.
    images = detector_images(detector, llm, question, response)
    return signed_gradient_field(detector, images, torch.ones(images.shape[0], dtype=torch.bool)).numpy()


def answer_o_proj_mean(llm, question: str, answer: str) -> np.ndarray:
    # (L, H, head_dim): o_proj input averaged over the answer's tokens only, after the full protocol prompt.
    geom = read_geometry(llm.model)
    rows = _answer_rows(llm, extraction_prompt(question), f" {answer}", "o")
    return rows.reshape(geom.n_layers, rows.shape[1], geom.n_heads, geom.head_dim).mean(dim=1).numpy()


def kmeans(X: np.ndarray, n_clusters: int, seed: int, n_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    # Plain Lloyd's-algorithm k-means (no sklearn dependency). X: (N, D). Returns (centroids (C, D), assignments (N,)).
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    centroid_idx = rng.choice(n, size=n_clusters, replace=False)
    centroids = X[centroid_idx].copy()
    assignments = np.full(n, -1, dtype=int)  # sentinel: no iteration has run yet

    for _iteration in range(n_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=-1)  # (N, C)
        new_assignments = dists.argmin(axis=1)
        converged = np.array_equal(new_assignments, assignments)
        assignments = new_assignments
        if converged:
            break
        for c in range(n_clusters):
            members = X[assignments == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)
    return centroids, assignments


def make_router(model_alias: str, detector: LoadedDetector, questions: dict[int, str], lm,
                global_heads: list[tuple[int, int]], m, seed: int, num_heads: int, head_dim: int) -> Callable[[str, str], dict[int, torch.Tensor]]:
    # questions: training half, QKV-Lens idx -> text. route() gives its direction cluster's pushes on its locate cluster's heads.
    manifest = {idx: rec for idx, rec in _load_manifest_text(model_alias, DATASET, detector.source, detector.n_segments).items() if idx in questions}
    mismatched = [idx for idx, rec in manifest.items() if normalize_question(rec["question"]) != normalize_question(questions[idx])]
    if mismatched:
        raise ValueError(f"QKV-Lens records {mismatched[:3]} hold different questions than the protocol at those indices")
    hallucinated = [(idx, rec) for idx, rec in manifest.items() if rec["label"] == 1]
    if len(hallucinated) < max(m.direction_n_clusters, m.locate_n_clusters):
        raise RuntimeError(f"only {len(hallucinated)} hallucinated training questions, need >= max(direction_n_clusters, locate_n_clusters)")
    log.info(f"3e: {len(hallucinated)} training-half hallucinated questions, direction_n_clusters={m.direction_n_clusters}, "
             f"locate_n_clusters={m.locate_n_clusters}")
    maps = [question_attribution_map(detector, lm, rec["question"], rec["response"]) for _, rec in progress(hallucinated, desc="3e: attribution maps", ncols=100)]
    X = np.stack([a.reshape(-1) for a in maps], axis=0)

    if m.locate_n_clusters == 1:
        locate_centroids, locate_heads = np.zeros((1, X.shape[1])), {0: list(global_heads)}
    else:
        locate_centroids, assignments = kmeans(X, m.locate_n_clusters, seed)
        locate_heads = {}
        for c in range(m.locate_n_clusters):
            members = [i for i in range(len(hallucinated)) if assignments[i] == c]
            if members:
                locate_heads[c] = top_k_heads(np.abs(np.mean([maps[i] for i in members], axis=0)), m.num_heads)
                log.info(f"3e: locate cluster {c} ({len(members)} members) -- heads {sorted(locate_heads[c])}")

    all_heads = sorted({lh for heads in locate_heads.values() for lh in heads})
    direction_centroids, assignments = kmeans(X, m.direction_n_clusters, seed)
    pushes: dict[int, dict[tuple[int, int], torch.Tensor]] = {}
    for c in range(m.direction_n_clusters):
        members = [hallucinated[i] for i in range(len(hallucinated)) if assignments[i] == c]
        if not members:
            continue
        diffs: dict[tuple[int, int], list[np.ndarray]] = {lh: [] for lh in all_heads}
        for _, rec in members:
            gold_hw = answer_o_proj_mean(lm, rec["question"], rec["gold"])
            own_hw = answer_o_proj_mean(lm, rec["question"], rec["response"])
            for layer, head in all_heads:
                diffs[(layer, head)].append(gold_hw[layer, head] - own_hw[layer, head])
        cluster = {}
        for lh, d in diffs.items():
            mean = np.mean(d, axis=0)
            norm = np.linalg.norm(mean)
            if norm >= 1e-12:
                unit = mean / norm
                cluster[lh] = torch.as_tensor(unit * float(np.std(np.stack(d) @ unit)), dtype=torch.float32)
        if cluster:
            pushes[c] = cluster

    def nearest(centroids: np.ndarray, vec: np.ndarray, valid) -> int:
        order = np.argsort(np.linalg.norm(centroids - vec[None, :], axis=-1))
        return next((int(c) for c in order if int(c) in valid), int(order[0]))

    combined: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
    routed: dict[tuple[str, str], dict[int, torch.Tensor]] = {}

    def route(question: str, unsteered: str) -> dict[int, torch.Tensor]:
        if (question, unsteered) in routed:
            return routed[(question, unsteered)]
        if not pushes:
            return {}
        vec = question_attribution_map(detector, lm, question, unsteered).reshape(-1)
        key = (nearest(direction_centroids, vec, pushes), nearest(locate_centroids, vec, locate_heads))
        if key not in combined:
            layers: dict[int, torch.Tensor] = {}
            for layer, head in locate_heads[key[1]]:
                push = pushes[key[0]].get((layer, head))
                if push is not None:
                    layers.setdefault(layer, torch.zeros(num_heads * head_dim))[head * head_dim : (head + 1) * head_dim] = push
            combined[key] = layers
        routed[(question, unsteered)] = combined[key]
        return combined[key]

    return route
