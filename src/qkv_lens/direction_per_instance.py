# DIRECTION, per-instance / proposal 3e: clusters training-fold hallucinated questions by signed IG attribution map (k-means), builds a 3a-style paired push per cluster, and routes each test question to its nearest cluster by its own unsteered response's attribution map. See docs/qkv_lens_for_direction.md section 3e.

from __future__ import annotations

import json
import re

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import read_geometry
from src.qkv_lens.detector_utils import (
    DATA_ROOT,
    LoadedDetector,
    _normalize,
    channel_names_for_source,
    signed_gradient_field,
    variant_dir_name,
)
from src.qkv_lens.locate import head_sites, top_k_heads
from src.qkv_lens.utils.prompt import format_prompt
from src.wrapper import Push, Site

log = get_logger(__name__)

_META_RESPONSE_RE = re.compile(r"^response:\s?(.*)$")
_META_GOLD_RE = re.compile(r"^gold:\s?(.*)$")


def _load_manifest_text(model_alias: str, dataset_name: str, source: str, n_segments: int) -> dict[int, dict]:
    # Returns {question_idx: {"label": int, "response": str, "gold": str}}, parsed from each record's meta.txt.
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
            meta_path = root / rec["dir"] / "meta.txt"
            response, gold = None, None
            for meta_line in meta_path.read_text().splitlines():
                m = _META_RESPONSE_RE.match(meta_line)
                if m:
                    response = m.group(1)
                    continue
                m = _META_GOLD_RE.match(meta_line)
                if m:
                    gold = m.group(1)
            if response is None or gold is None:
                continue
            # gold is a repr'd Python list, e.g. "['answer text']" -- take the first (only) entry.
            gold_list = eval(gold, {"__builtins__": {}}, {})
            out[int(rec["idx"])] = {
                "label": int(rec["label"]), "response": response.strip(), "gold": gold_list[0].strip(),
            }
    return out


def capture_last_hidden_o_proj(llm, text: str) -> np.ndarray:
    # Returns (n_layers, n_heads, head_dim): o_proj.input, token-meaned over every position of a teacher-forced pass over `text`.
    from src.qkv_lens.utils.activations import get_o_proj

    geom = read_geometry(llm.model)
    captured: list[torch.Tensor | None] = [None] * geom.n_layers

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            captured[layer_idx] = inputs[0][0].detach().to("cpu", torch.float32)  # (seq, D_q)
        return hook

    handles = [get_o_proj(llm.model, l).register_forward_pre_hook(make_hook(l)) for l in range(geom.n_layers)]
    try:
        input_ids = llm.tokenizer(text, return_tensors="pt").input_ids.to(llm.device)
        with torch.no_grad():
            llm.model(input_ids)
    finally:
        for h in handles:
            h.remove()

    stacked = torch.stack(captured, dim=0)  # (L, seq, D_q)
    return stacked.reshape(geom.n_layers, stacked.shape[1], geom.n_heads, geom.head_dim).mean(dim=1).numpy()  # (L, H, head_dim)


def question_attribution_map(detector: LoadedDetector, llm, question_text: str, response_text: str) -> np.ndarray:
    # Returns (L, M): signed attribution map for one (question, response) pair, scored by `detector` -- used both to cluster training questions and to route a test question. Primer-free "Q: ... A: ..." prompt, matching load_examples' own extraction convention.
    from src._vendor.qkv_hooks import get_decoder_layers

    geom = read_geometry(llm.model)
    text = f"Q: {question_text}\nA: {response_text}"
    input_ids = llm.tokenizer(text, return_tensors="pt").input_ids.to(llm.device)

    captured: list[torch.Tensor | None] = [None] * geom.n_layers
    layers = get_decoder_layers(llm.model)

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            # q_proj's output directly (post-bias), matching the detector's own source="q" field exactly.
            captured[layer_idx] = output[0].detach().to("cpu", torch.float32)  # (seq, D_q)
        return hook

    handles = [layers[l].self_attn.q_proj.register_forward_hook(make_hook(l)) for l in range(geom.n_layers)]
    try:
        with torch.no_grad():
            llm.model(input_ids)
    finally:
        for h in handles:
            h.remove()

    channel_names = channel_names_for_source(detector.source)
    field_rows = [c.reshape(-1, geom.n_heads, geom.head_dim).mean(dim=-1) for c in captured]  # each (seq, H)
    field = torch.stack(field_rows, dim=0)  # (L, seq, H)
    field = field.permute(1, 0, 2).unsqueeze(-1)  # (seq, L, H, 1) -- channel axis last, 1 channel ("H")
    field = _normalize(field, detector.stats, channel_names)
    images = field.permute(0, 3, 1, 2).contiguous()  # (seq, C, L, M)
    mask = torch.ones(images.shape[0], dtype=torch.bool)

    grad = signed_gradient_field(detector, images, mask)  # (L, M)
    return grad.numpy()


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


def make_direction_per_instance(
    cfg, qkv_lens_cfg, detector: LoadedDetector, question_idxs: list[int], questions: list[dict], llm,
    alpha_for_module: dict[str, float], direction_n_clusters: int = 2, locate_n_clusters: int = 1, num_heads: int = 48,
):
    # Binds this fold's training data. Returns direction(llm, sites, question, unsteered_text) -> {Site: Push}. DIRECTION and LOCATE each run their own independent k-means over the same attribution maps; a test question routes to its nearest cluster on each axis separately, and its push dict is direction_cluster's push values restricted to locate_cluster's own sites. locate_n_clusters=1 is today's single global head set -- see docs/locate_overlap_analysis.md.
    question_text_by_idx = {q["idx"]: q["question"] for q in questions}
    manifest_text = _load_manifest_text(cfg.llm.alias, cfg.dataset.name, detector.source, detector.n_segments)
    train_hallucinated = [
        (idx, rec) for idx, rec in manifest_text.items()
        if idx in set(question_idxs) and rec["label"] == 1
    ]
    max_clusters = max(direction_n_clusters, locate_n_clusters)
    if len(train_hallucinated) < max_clusters:
        raise RuntimeError(
            f"only {len(train_hallucinated)} hallucinated training questions available, "
            f"need at least max(direction_n_clusters, locate_n_clusters)={max_clusters}"
        )
    log.info(
        f"3e: {len(train_hallucinated)} training-fold hallucinated questions -- "
        f"direction_n_clusters={direction_n_clusters}, locate_n_clusters={locate_n_clusters}"
    )

    attribution_maps = []
    for idx, rec in progress(train_hallucinated, desc="3e: attribution maps", ncols=100):
        attribution_maps.append(question_attribution_map(detector, llm, question_text_by_idx[idx], rec["response"]))

    direction_centroids: np.ndarray | None = None
    locate_centroids: np.ndarray | None = None
    locate_cluster_sites: dict[int, list[Site]] = {}
    cluster_pushes_cache: dict[int, dict[Site, Push]] = {}
    # Keyed by (nearest_direction, nearest_locate) so every question routed to the same pair gets the SAME
    # dict object back -- run_fold's STEER batching groups by id(pushes), so a fresh dict per call here
    # would silently defeat batching (every question its own group of 1).
    combined_pushes_cache: dict[tuple[int, int], dict[Site, Push]] = {}

    def _flatten(attr_map: np.ndarray) -> np.ndarray:
        return attr_map.reshape(-1)

    def _build_locate_clusters(global_sites: list[Site], head_dim: int) -> None:
        nonlocal locate_centroids
        if locate_n_clusters == 1:
            locate_cluster_sites[0] = global_sites
            locate_centroids = np.zeros((1, attribution_maps[0].size))
            return
        X = np.stack([_flatten(m) for m in attribution_maps], axis=0)  # (N, L*M)
        locate_centroids, assignments = kmeans(X, locate_n_clusters, qkv_lens_cfg.seed)
        for l in range(locate_n_clusters):
            member_rows = [i for i in range(len(train_hallucinated)) if assignments[i] == l]
            if not member_rows:
                log.info(f"3e: locate cluster {l} is empty, skipping")
                continue
            mean_map = np.stack([attribution_maps[i] for i in member_rows], axis=0).mean(axis=0)  # (L, M)
            top_heads = top_k_heads(np.abs(mean_map), num_heads)
            cluster_sites = [site for layer, head in top_heads for site in head_sites(layer, head, head_dim)]
            locate_cluster_sites[l] = cluster_sites
            log.info(f"3e: locate cluster {l} ({len(member_rows)} members) -- heads {sorted(top_heads)}")

    def _build_direction_clusters(all_sites: list[Site], geom) -> None:
        nonlocal direction_centroids
        X = np.stack([_flatten(m) for m in attribution_maps], axis=0)  # (N, L*M)
        direction_centroids, assignments = kmeans(X, direction_n_clusters, qkv_lens_cfg.seed)

        for c in range(direction_n_clusters):
            member_rows = [i for i in range(len(train_hallucinated)) if assignments[i] == c]
            if not member_rows:
                log.info(f"3e: direction cluster {c} is empty, skipping")
                continue
            members = [train_hallucinated[i] for i in member_rows]

            # all_sites: union of every locate cluster's own sites, so pushes exist at whatever heads any locate cluster might select -- cheap, capture_last_hidden_o_proj already captures every layer/head per question.
            per_site_diffs: dict[Site, list[np.ndarray]] = {site: [] for site in all_sites}
            for idx, rec in members:
                prompt = format_prompt({"question": question_text_by_idx[idx]})
                gold_hw = capture_last_hidden_o_proj(llm, f"{prompt} {rec['gold']}")
                own_hw = capture_last_hidden_o_proj(llm, f"{prompt} {rec['response']}")
                for site in all_sites:
                    head = site.start // geom.head_dim
                    per_site_diffs[site].append(gold_hw[site.layer, head] - own_hw[site.layer, head])

            pushes: dict[Site, Push] = {}
            for site, diffs in per_site_diffs.items():
                d_q = np.mean(diffs, axis=0)
                norm = np.linalg.norm(d_q)
                if norm < 1e-12:
                    continue
                unit_direction = d_q / norm
                proj_val_std = float(np.std(np.stack(diffs) @ unit_direction))
                alpha = alpha_for_module[site.module]
                pushes[site] = Push(vector=torch.as_tensor(unit_direction * proj_val_std * alpha, dtype=torch.float32))
            cluster_pushes_cache[c] = pushes

    def _nearest_cluster(centroids: np.ndarray, test_vec: np.ndarray, non_empty: set[int]) -> int:
        dists = np.linalg.norm(centroids - test_vec[None, :], axis=-1)
        order = np.argsort(dists)
        for c in order:
            if int(c) in non_empty:
                return int(c)
        return int(order[0])

    def direction(llm, sites: list[Site], question: dict, unsteered_text: str) -> dict[Site, Push]:
        geom = read_geometry(llm.model)
        if locate_centroids is None:
            _build_locate_clusters(sites, geom.head_dim)
        if direction_centroids is None:
            all_sites = {s for cluster_sites in locate_cluster_sites.values() for s in cluster_sites}
            _build_direction_clusters(list(all_sites), geom)

        test_map = question_attribution_map(detector, llm, question["question"], unsteered_text)
        test_vec = _flatten(test_map)

        non_empty_direction = {c for c in cluster_pushes_cache if cluster_pushes_cache[c]}
        if not non_empty_direction:
            return {}
        nearest_direction = _nearest_cluster(direction_centroids, test_vec, non_empty_direction)

        non_empty_locate = set(locate_cluster_sites)
        nearest_locate = _nearest_cluster(locate_centroids, test_vec, non_empty_locate)

        key = (nearest_direction, nearest_locate)
        if key not in combined_pushes_cache:
            cluster_sites = set(locate_cluster_sites[nearest_locate])
            pushes = cluster_pushes_cache[nearest_direction]
            combined_pushes_cache[key] = {site: push for site, push in pushes.items() if site in cluster_sites}
        return combined_pushes_cache[key]

    return direction
