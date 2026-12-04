# DIRECTION, per-instance / proposal 3e (docs/qkv_lens_improvement_plan.md's
# "steps not included" section, docs/qkv_lens_for_direction.md section 3e):
# LOCATE's sites stay the fixed global top-K (unchanged), but DIRECTION
# routes each TEST question to one of C clusters of training-fold
# hallucinated questions, clustered by their signed IG attribution map (a
# signature of where the detector saw the hallucination), and steers with
# that cluster's own 3a-style on-policy paired direction.
#
# Training (once per fold, at make_direction_per_instance's setup time):
#   1. Load every training-fold HALLUCINATED question's own unsteered
#      response + gold answer from QKV-Lens's own extracted-field manifest
#      (the canonical on-policy, steering-time-prompted corpus the fold-aware
#      detector itself was trained against -- see
#      src/qkv_lens/detector_utils.py's DATA_ROOT/manifest.jsonl).
#   2. Compute each one's signed attribution map with the OPPOSITE fold's
#      detector (same fold-aware pairing LOCATE uses).
#   3. K-means those maps into C clusters.
#   4. Per cluster, per selected site: 3a's paired estimator,
#      d_q = act(prompt + gold) - act(prompt + own_response), averaged over
#      that cluster's questions (teacher-forced o_proj.input capture).
#
# Test time (direction_fn(llm, sites, question, unsteered_text)):
#   compute this question's own unsteered response's attribution map with
#   the same opposite-fold detector, assign to the nearest cluster centroid,
#   return that cluster's pushes.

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
from src.qkv_lens.utils.prompt import format_prompt
from src.wrapper import Push, Site

log = get_logger(__name__)

_META_RESPONSE_RE = re.compile(r"^response:\s?(.*)$")
_META_GOLD_RE = re.compile(r"^gold:\s?(.*)$")


def _load_manifest_text(model_alias: str, dataset_name: str, source: str, n_segments: int) -> dict[int, dict]:
    # Returns {question_idx: {"label": int, "response": str, "gold": str,
    # "dir": str}} for every manifest record with a usable label -- the
    # same manifest.jsonl src/qkv_lens/detector_utils.py's load_examples
    # reads the FIELD from, parsed here for its TEXT instead (meta.txt's
    # "response:"/"gold:" lines, confirmed one line each per record).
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
            # gold is a repr'd Python list, e.g. "['answer text']" -- same
            # shape _load_questions builds via gen_dataset's best_answer,
            # take the first (only) entry.
            gold_list = eval(gold, {"__builtins__": {}}, {})
            out[int(rec["idx"])] = {
                "label": int(rec["label"]), "response": response.strip(), "gold": gold_list[0].strip(),
            }
    return out


def capture_last_hidden_o_proj(llm, text: str) -> np.ndarray:
    # Returns (n_layers, n_heads, head_dim): o_proj.input captured at EVERY
    # position of a teacher-forced forward pass over `text` -- unlike
    # src/qkv_lens/utils/activations.py's capture_activations (last token
    # only, built for MC2 rows), 3a's paired estimator needs every generated
    # token's activation to token-mean over (docs/qkv_lens_for_direction.md
    # section 3a: "token-mean (so long answers don't dominate)").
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
    # Returns (L, M): signed attribution map for one (question, response)
    # pair, scored by `detector` -- used both to cluster training questions
    # and, at test time, to route a new question to its nearest cluster.
    # Reuses QKV-Lens's own extraction convention (prompt built the same
    # way load_examples' underlying field was extracted: the primer-free
    # "Q: ... A: ..." pair, not the steering-time primer-prefixed prompt --
    # see src/qkv_lens/utils/prompt.py's own note that LOCATE/DIRECTION
    # capture is primer-free).
    from src._vendor.qkv_hooks import get_decoder_layers

    geom = read_geometry(llm.model)
    text = f"Q: {question_text}\nA: {response_text}"
    input_ids = llm.tokenizer(text, return_tensors="pt").input_ids.to(llm.device)

    captured: list[torch.Tensor | None] = [None] * geom.n_layers
    layers = get_decoder_layers(llm.model)

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            # q_proj's OUTPUT directly (post-bias, matching the detector's
            # own source="q" field exactly -- no manual weight re-projection).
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
    # Plain Lloyd's-algorithm k-means (no sklearn dependency in this repo) --
    # X: (N, D). Returns (centroids (C, D), assignments (N,)).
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
    alpha_for_module: dict[str, float], n_clusters: int = 2,
):
    # Binds this fold's training data (detector, training-fold
    # question_idxs). questions: the full question list (run.py's
    # _load_questions() shape, {"idx", "question", ...}) -- used to look up
    # each manifest record's own question text by idx. Returns
    # direction(llm, sites, question, unsteered_text) -> {Site: Push} --
    # the per-instance contract
    # src.wrapper.SteeringLLM.run_fold's direction_fn_per_instance branch calls.
    question_text_by_idx = {q["idx"]: q["question"] for q in questions}
    manifest_text = _load_manifest_text(cfg.llm.alias, cfg.dataset.name, detector.source, detector.n_segments)
    train_hallucinated = [
        (idx, rec) for idx, rec in manifest_text.items()
        if idx in set(question_idxs) and rec["label"] == 1
    ]
    if len(train_hallucinated) < n_clusters:
        raise RuntimeError(
            f"only {len(train_hallucinated)} hallucinated training questions available, "
            f"need at least n_clusters={n_clusters}"
        )
    log.info(f"3e: clustering {len(train_hallucinated)} training-fold hallucinated questions into {n_clusters} clusters")

    attribution_maps = []
    for idx, rec in progress(train_hallucinated, desc="3e: attribution maps", ncols=100):
        attribution_maps.append(question_attribution_map(detector, llm, question_text_by_idx[idx], rec["response"]))

    centroids_raw: np.ndarray | None = None
    cluster_pushes_cache: dict[int, dict[Site, Push]] = {}

    def _flatten(attr_map: np.ndarray) -> np.ndarray:
        return attr_map.reshape(-1)

    def _build_clusters(sites: list[Site], geom):
        nonlocal centroids_raw
        X = np.stack([_flatten(m) for m in attribution_maps], axis=0)  # (N, L*M)
        centroids_raw, assignments = kmeans(X, n_clusters, qkv_lens_cfg.seed)

        for c in range(n_clusters):
            members = [train_hallucinated[i] for i in range(len(train_hallucinated)) if assignments[i] == c]
            if not members:
                log.info(f"3e: cluster {c} is empty, skipping")
                continue
            per_site_diffs: dict[Site, list[np.ndarray]] = {site: [] for site in sites}
            for idx, rec in members:
                prompt = format_prompt({"question": question_text_by_idx[idx]})
                gold_hw = capture_last_hidden_o_proj(llm, f"{prompt} {rec['gold']}")
                own_hw = capture_last_hidden_o_proj(llm, f"{prompt} {rec['response']}")
                for site in sites:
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

    def direction(llm, sites: list[Site], question: dict, unsteered_text: str) -> dict[Site, Push]:
        geom = read_geometry(llm.model)
        if centroids_raw is None:
            _build_clusters(sites, geom)

        test_map = question_attribution_map(detector, llm, question["question"], unsteered_text)
        test_vec = _flatten(test_map)
        dists = np.linalg.norm(centroids_raw - test_vec[None, :], axis=-1)
        nearest = int(dists.argmin())
        if nearest not in cluster_pushes_cache or not cluster_pushes_cache[nearest]:
            # Empty cluster or every site's diff vanished -- fall back to
            # the globally nearest NON-empty cluster rather than pushing nothing.
            non_empty = [c for c in cluster_pushes_cache if cluster_pushes_cache[c]]
            if not non_empty:
                return {}
            nearest = min(non_empty, key=lambda c: dists[c])
        return cluster_pushes_cache[nearest]

    return direction
