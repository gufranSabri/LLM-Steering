# DIRECTION, Step 5 / proposal 3c (docs/qkv_lens_improvement_plan.md Step 5,
# docs/qkv_lens_for_direction.md section 3c): a weights-only pullback of the
# detector's own gradient through the fixed linear readout section 2.2
# derives -- no LLM forward/backward pass needed at push time, only the
# model's weights, the detector's signed gradient on training-fold examples
# (src/qkv_lens/detector_utils.signed_gradient_field), and a one-time
# per-layer RMS estimate.
#
# Per docs/qkv_lens_for_direction.md section 2.2, cell (l, m) of the H-only
# field (source="q", one segment per query head) is
#   cell[l, m](t) = <r[l, m], x_l(t)> / rms(x_l(t)) + b_bar[l, m]
# with r[l, m] = gamma_l (elementwise) mean_rows(W_Q^l[head m's rows]).
# A push delta at site (l, h) adds W_O^l[:, h] delta to x_{l+1}(t) and every
# later layer's residual stream it's added into, so cell (l', m) for l' > l
# moves, to first order, by <r[l', m], W_O^l[:, h] delta> / rms_l'. Summing
# the detector's own signed gradient g_bar[l', m] (the field-standardized
# gradient, so divided again by the channel std sigma_c) over every
# downstream cell gives the direction this module computes:
#   d_s ∝ -W_O^l[:, h]^T  sum_{l' > l, m}  g_bar[l', m] * r[l', m] / (sigma_c * rms_l')
#
# make_direction_3c(...) returns direction(llm, sites) -> dict[Site, Push],
# the same contract src/qkv_lens/direction.py's make_direction uses.

from __future__ import annotations

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.qkv_lens.detector_utils import LoadedDetector, load_examples, signed_gradient_field
from src.wrapper import Push, Site

log = get_logger(__name__)


def estimate_layer_rms(llm, n_prompts: int = 32, seed: int = 42) -> np.ndarray:
    # Returns (n_layers,): the mean RMS of the residual stream ENTERING each
    # decoder layer (i.e. that layer's input_layernorm's own input), over a
    # small sample of real prompts -- a cheap, one-time, per-model constant,
    # not per training example. TruthfulQA's own generation-split questions
    # are reused as a convenient real-text sample (no labels needed here).
    from datasets import load_dataset

    geom = read_geometry(llm.model)
    rng = np.random.default_rng(seed)
    gen_dataset = load_dataset("truthfulqa/truthful_qa", "generation")["validation"]
    idxs = rng.choice(len(gen_dataset), size=min(n_prompts, len(gen_dataset)), replace=False)

    sums = np.zeros(geom.n_layers)
    counts = np.zeros(geom.n_layers)

    captured: list[torch.Tensor | None] = [None] * geom.n_layers

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            captured[layer_idx] = inputs[0].detach()
        return hook

    layers = get_decoder_layers(llm.model)
    handles = [layers[l].input_layernorm.register_forward_pre_hook(make_hook(l)) for l in range(geom.n_layers)]

    try:
        with torch.no_grad():
            for i in progress(idxs, desc="estimating layer RMS", ncols=100):
                question = gen_dataset[int(i)]["question"]
                input_ids = llm.tokenizer(question, return_tensors="pt").input_ids.to(llm.device)
                llm.model(input_ids)
                for l in range(geom.n_layers):
                    x = captured[l][0].float()  # (seq, hidden)
                    rms = x.pow(2).mean(dim=-1).sqrt()  # (seq,)
                    sums[l] += rms.sum().item()
                    counts[l] += rms.shape[0]
    finally:
        for h in handles:
            h.remove()

    return sums / counts


def compute_r_vectors(llm) -> np.ndarray:
    # Returns (n_layers, n_heads, hidden_size): r[l, m] = gamma_l (elementwise)
    # mean_rows(W_Q^l[head m's rows]) -- section 2.2's fixed per-(layer,head)
    # readout vector, computable from weights alone. Q-only (source="q"): no
    # K/V readout needed, and n_segments == n_heads so "segment m" IS head m.
    geom = read_geometry(llm.model)
    layers = get_decoder_layers(llm.model)
    r = np.zeros((geom.n_layers, geom.n_heads, geom.hidden_size), dtype=np.float64)

    for l in range(geom.n_layers):
        gamma = layers[l].input_layernorm.weight.detach().to(torch.float64).cpu().numpy()  # (hidden,)
        w_q = layers[l].self_attn.q_proj.weight.detach().to(torch.float64).cpu().numpy()  # (D_q, hidden)
        for m in range(geom.n_heads):
            rows = w_q[m * geom.head_dim:(m + 1) * geom.head_dim, :]  # (head_dim, hidden)
            r[l, m] = gamma * rows.mean(axis=0)

    return r


def mean_signed_gradient(
    model_alias: str, dataset_name: str, question_idxs: list[int],
    n_examples: int, seed: int, detector: LoadedDetector,
) -> np.ndarray:
    # Returns (n_layers, n_heads): mean signed gradient g_bar[l, m] of the
    # detector logit w.r.t. the standardized field, over up to n_examples
    # held-out HALLUCINATED training-fold examples -- per
    # docs/qkv_lens_for_direction.md 3b, averaging "all, only hallucinated
    # ones, or weighted by p_D"; hallucinated-only matches 3a's own
    # training-question selection (the gap this direction should target).
    examples = load_examples(
        model_alias, dataset_name, detector, n_examples=n_examples,
        question_idxs=question_idxs, seed=seed,
    )
    hallucinated = [(images, mask) for images, mask, label in examples if label == 1]
    if not hallucinated:
        raise RuntimeError(
            f"no hallucinated examples found for {model_alias}/{dataset_name} among the "
            f"{len(question_idxs)} requested question indices"
        )

    acc = None
    for images, mask in progress(hallucinated, desc="3c: signed gradient", ncols=100):
        grad = signed_gradient_field(detector, images, mask)  # (L, M)
        acc = grad.numpy() if acc is None else acc + grad.numpy()
    return acc / len(hallucinated)


def make_direction_3c(
    cfg, qkv_lens_cfg, detector: LoadedDetector, question_idxs: list[int], llm, tuning_batch,
):
    # Binds this fold's data (detector, training-fold question_idxs already
    # restricted by the caller) and this model's own weights-only constants
    # (r vectors, layer RMS -- computed once, reused for every site this
    # fold needs). tuning_batch: o_proj.input ActivationBatch (same one
    # src/qkv_lens/direction.py uses) -- proj_val_std is still the real
    # activation-space std at the PUSH site (o_proj.input), per
    # docs/qkv_lens_for_direction.md's "unit-normalize, and scale by
    # proj_val_std"; only the unit direction itself comes from 3c's pullback
    # instead of the mass-mean shift. Returns direction(llm, sites) ->
    # {Site: Push}, the same contract src/qkv_lens/direction.py's
    # make_direction uses.
    sigma_c = float(detector.stats["H"]["std"])
    r_vectors = compute_r_vectors(llm)              # (L, H, hidden)
    layer_rms = estimate_layer_rms(llm)              # (L,)
    g_bar = mean_signed_gradient(
        cfg.llm.alias, cfg.dataset.name, question_idxs,
        qkv_lens_cfg.attribution_n_examples, qkv_lens_cfg.seed, detector,
    )  # (L, H)

    pushes_cache: dict[Site, Push] = {}

    def direction(llm, sites: list[Site]) -> dict[Site, Push]:
        geom = read_geometry(llm.model)
        layers = get_decoder_layers(llm.model)

        pushes: dict[Site, Push] = {}
        for site in sites:
            if site in pushes_cache:
                pushes[site] = pushes_cache[site]
                continue

            layer, head = site.layer, site.start // geom.head_dim
            w_o = layers[layer].self_attn.o_proj.weight.detach().to(torch.float64).cpu().numpy()  # (hidden, D_q)
            w_o_head = w_o[:, head * geom.head_dim:(head + 1) * geom.head_dim]  # (hidden, head_dim)

            pullback = np.zeros(geom.hidden_size, dtype=np.float64)
            for l_prime in range(layer + 1, geom.n_layers):
                for m in range(geom.n_heads):
                    pullback += g_bar[l_prime, m] * r_vectors[l_prime, m] / layer_rms[l_prime]
            pullback /= sigma_c

            # d_s = -W_O[:, h]^T @ pullback (section 3c's formula) -- w_o_head
            # is (hidden, head_dim) so its transpose contracts hidden -> head_dim.
            d_s = -(w_o_head.T @ pullback)  # (head_dim,)
            norm = np.linalg.norm(d_s)
            if norm < 1e-12:
                # Dead site (docs/qkv_lens_for_direction.md section 3b): no
                # layer > `layer` exists (last-layer sites) or every
                # downstream gradient is exactly zero -- 3c has nothing to
                # push here by construction, so skip it rather than push a
                # meaningless zero-norm "unit" direction.
                log.info(f"3c: site {site} is a dead site (zero pullback) -- skipping this push")
                continue
            unit_direction = d_s / norm

            activations = tuning_batch.head_wise[:, layer, head, :]  # (N, head_dim)
            proj_val_std = float(np.std(activations @ unit_direction.T))

            push = Push(vector=torch.as_tensor(unit_direction * proj_val_std, dtype=torch.float32))
            pushes_cache[site] = push
            pushes[site] = push
        return pushes

    return direction
