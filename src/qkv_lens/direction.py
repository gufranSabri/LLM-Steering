# Per-instance DIRECTION in the detector's own space (o_proj input or q_proj output): k-means over training-half untruthful answers'
# detector gradients, one (truthful - untruthful) push per cluster and head sized by ITI's rule, nearest-cluster routing.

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
from src.qkv_lens.detector_utils import LoadedDetector, _normalize, detector_data_root, question_of, signed_gradient_field
from src.qkv_lens.locate import DATASET, require_head_cells, top_k_heads

log = get_logger(__name__)

_META_QUESTION_RE = re.compile(r"Q: (.*)\nA:\nresponse:")
_META_RESPONSE_RE = re.compile(r"^response:\s?(.*)$")


def _load_records(detector: LoadedDetector, model_alias: str) -> list[dict]:
    # [{"question_idx", "label", "question", "response"}] per labelled record of the detector's field, in QKV-Lens numbering, from meta.txt.
    root = detector_data_root(detector, model_alias, DATASET)
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no extracted field at {root} -- same requirement as load_examples")

    out = []
    with open(manifest_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("label", -1) not in (0, 1) or rec.get("n_tokens", 0) <= 0:
                continue
            meta = (root / rec["dir"] / "meta.txt").read_text()
            question = _META_QUESTION_RE.search(meta)
            response = next((m.group(1) for m in map(_META_RESPONSE_RE.match, meta.splitlines()) if m), None)
            if question is None or response is None:
                continue
            out.append({"question_idx": question_of(rec), "label": int(rec["label"]), "question": question.group(1), "response": response.strip()})
    return out


# QKV-Lens truncate_runon: a response is kept up to its first newline or fabricated "Q:" turn.
_RUNON_RE = re.compile(r"\bQ:\s|\n")


def first_line(response: str) -> str:
    match = _RUNON_RE.search(response, len(response) - len(response.lstrip()))
    kept = response[: match.start()].rstrip() if match else response
    return kept or response


def extraction_prompt(question: str) -> str:
    # QKV-Lens configs/truthfulqa(_mc2) prompt_template: the protocol prompt with a trailing "\nA:".
    return f"{generation_prompt(question)}\nA:"


def _answer_rows(llm, prefix: str, answer: str, source: str) -> torch.Tensor:
    # (T, L, D) at the answer's own token positions, teacher-forced after prefix as QKV-Lens capture_teacher_forced does;
    # source "q" = q_proj output, "o" = o_proj input.
    prefix_ids = llm.tokenizer(prefix, return_tensors="pt").input_ids
    ids = llm.tokenizer(prefix + answer, return_tensors="pt").input_ids
    start = prefix_ids.shape[-1] - (0 if torch.equal(ids[0, : prefix_ids.shape[-1]], prefix_ids[0]) else 1)
    layers = get_decoder_layers(llm.model)
    captured: list = [None] * len(layers)

    def record(l: int, tensor: torch.Tensor) -> None:
        captured[l] = tensor[0].detach().to("cpu", torch.float32)

    handles = [
        layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, inputs, l=l: record(l, inputs[0])) if source == "o"
        else layer.self_attn.q_proj.register_forward_hook(lambda _m, _i, output, l=l: record(l, output))
        for l, layer in enumerate(layers)
    ]
    try:
        with torch.no_grad():
            llm.model(ids.to(llm.device))
    finally:
        for h in handles:
            h.remove()
    return torch.stack(captured, dim=1)[start:]


def answer_field(llm, question: str, response: str, n_segments: int, source: str) -> torch.Tensor:
    # (T, L, M, 1), built as QKV-Lens extraction builds a q or o field: extraction prompt, first-line answer, answer tokens only, segment means.
    rows = _answer_rows(llm, extraction_prompt(question), f" {first_line(response)}", source)
    return rows.reshape(*rows.shape[:2], n_segments, -1).mean(-1).unsqueeze(-1)


def detector_images(detector: LoadedDetector, llm, question: str, response: str) -> torch.Tensor:
    # (T, 1, L, M): the detector's input for one answer, normalised with its training stats.
    field = _normalize(answer_field(llm, question, response, detector.n_segments, detector.source), detector.stats)
    return field.permute(0, 3, 1, 2).contiguous()


def question_attribution_map(detector: LoadedDetector, llm, question: str, response: str) -> np.ndarray:
    # (L, H): signed detector gradient for one answer -- clusters training answers and routes test questions.
    images = detector_images(detector, llm, question, response)
    return signed_gradient_field(detector, images, torch.ones(images.shape[0], dtype=torch.bool)).numpy()


def answer_head_means(llm, question: str, answer: str, source: str) -> np.ndarray:
    # (L, H, head_dim): the source's per-head vectors (q_proj output or o_proj input) averaged over the answer's tokens, after the full protocol prompt.
    geom = read_geometry(llm.model)
    rows = _answer_rows(llm, extraction_prompt(question), f" {answer}", source)
    return rows.reshape(rows.shape[0], geom.n_layers, geom.n_heads, geom.head_dim).mean(dim=0).numpy()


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
    # questions: training half, QKV-Lens idx -> text. route() gives its direction cluster's pushes on its locate cluster's heads,
    # as {layer: vector in the detector's source space}.
    require_head_cells(detector, num_heads)
    records = [r for r in _load_records(detector, model_alias) if r["question_idx"] in questions]
    mismatched = sorted({r["question_idx"] for r in records if normalize_question(r["question"]) != normalize_question(questions[r["question_idx"]])})
    if mismatched:
        raise ValueError(f"QKV-Lens records for questions {mismatched[:3]} hold different questions than the protocol at those indices")
    untruthful = [r for r in records if r["label"] == 1]
    if len(untruthful) < max(m.direction_n_clusters, m.locate_n_clusters):
        raise RuntimeError(f"only {len(untruthful)} untruthful training answers, need >= max(direction_n_clusters, locate_n_clusters)")
    log.info(f"3e [{detector.source}]: {len(untruthful)} untruthful / {len(records) - len(untruthful)} truthful training-half answers, "
             f"direction_n_clusters={m.direction_n_clusters}, "
             f"locate_n_clusters={m.locate_n_clusters}")
    maps = [question_attribution_map(detector, lm, rec["question"], rec["response"]) for rec in progress(untruthful, desc=f"3e [{detector.source}]: attribution maps", ncols=100)]
    X = np.stack([a.reshape(-1) for a in maps], axis=0)

    if m.locate_n_clusters == 1:
        locate_centroids, locate_heads = np.zeros((1, X.shape[1])), {0: list(global_heads)}
    else:
        locate_centroids, assignments = kmeans(X, m.locate_n_clusters, seed)
        locate_heads = {}
        for c in range(m.locate_n_clusters):
            members = [i for i in range(len(untruthful)) if assignments[i] == c]
            if members:
                locate_heads[c] = top_k_heads(np.abs(np.mean([maps[i] for i in members], axis=0)), m.num_heads)
                log.info(f"3e [{detector.source}]: locate cluster {c} ({len(members)} members) -- heads {sorted(locate_heads[c])}")

    all_heads = sorted({lh for heads in locate_heads.values() for lh in heads})
    direction_centroids, assignments = kmeans(X, m.direction_n_clusters, seed)
    # (N, K, head_dim): every training answer's vectors on the candidate heads, token-averaged.
    head_index = tuple(np.array(all_heads).T)
    vectors = np.stack([answer_head_means(lm, r["question"], r["response"], detector.source)[head_index]
                        for r in progress(records, desc=f"3e [{detector.source}]: training answers", ncols=100)])
    labels = np.array([r["label"] for r in records])
    question_ids = np.array([r["question_idx"] for r in records])
    truthful_mean = {q: vectors[(question_ids == q) & (labels == 0)].mean(axis=0) for q in set(question_ids[labels == 0].tolist())}
    untruthful_rows = np.flatnonzero(labels == 1)
    pushes: dict[int, dict[tuple[int, int], torch.Tensor]] = {}
    for c in range(m.direction_n_clusters):
        rows = [i for i, a in zip(untruthful_rows, assignments) if a == c and question_ids[i] in truthful_mean]
        if not rows:
            continue
        mean = np.mean([truthful_mean[question_ids[i]] for i in rows], axis=0) - vectors[rows].mean(axis=0)
        cluster = {}
        for k, lh in enumerate(all_heads):
            norm = np.linalg.norm(mean[k])
            if norm >= 1e-12:
                unit = mean[k] / norm
                cluster[lh] = torch.as_tensor(unit * float(np.std(vectors[:, k] @ unit)), dtype=torch.float32)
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
