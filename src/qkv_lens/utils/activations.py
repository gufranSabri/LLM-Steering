# Captures per-layer, per-head activations at a single site (either
# self_attn.o_proj's input -- the concatenated multi-head tensor right
# before the output projection -- or self_attn.q_proj's output, the
# detector's own read coordinate, see src/qkv_lens/locate.py's head_sites),
# last-token-only, one static vector per prompt -- ported from
# honest_llama/interveners.py's Collector + utils.py's
# get_llama_activations_pyvene.
#
# Unlike qkv_hooks.py's capture_all (which captures Q/K/V per GENERATED
# token for live autoregressive generation), this runs ONE forward pass per
# prompt and keeps only the last position -- ITI's probes/direction are
# trained on this single per-prompt snapshot, not a per-token sequence.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src._vendor.progress import progress
from src.qkv_lens.utils.tokenize import TokenizedRow

CAPTURE_SITES = ("o_proj_input", "q_proj_output")


def get_o_proj(model, layer_idx: int) -> torch.nn.Module:
    return get_decoder_layers(model)[layer_idx].self_attn.o_proj


def get_q_proj(model, layer_idx: int) -> torch.nn.Module:
    return get_decoder_layers(model)[layer_idx].self_attn.q_proj


@dataclass
class ActivationBatch:
    # head_wise: (N, L, H, D_head); question_idx/labels: (N,)
    head_wise: np.ndarray
    question_idx: np.ndarray
    labels: np.ndarray


@torch.no_grad()
def capture_activations(
    llm, rows: list[TokenizedRow], desc: str = "activations", site: str = "o_proj_input"
) -> ActivationBatch:
    # llm: a src.wrapper.SteeringLLM -- this is ITI's own data-loading code,
    # using only the wrapper's model/tokenizer/device, per the wrapper's
    # design (plug-ins own their own data end to end). site picks which
    # tensor to hook: "o_proj_input" (ITI's original site) or
    # "q_proj_output" -- same (L, H, head_dim) shape either way, since both
    # are the full D_q = num_heads * head_dim tensor before any head split.
    if site not in CAPTURE_SITES:
        raise ValueError(f"site must be one of {CAPTURE_SITES}, got {site!r}")
    geom = read_geometry(llm.model)
    n_layers, n_heads, head_dim = geom.n_layers, geom.n_heads, geom.head_dim

    captured: list[torch.Tensor | None] = [None] * n_layers

    if site == "o_proj_input":
        def make_hook(layer_idx: int):
            def hook(_module, inputs):
                # inputs[0]: (1, seq, num_heads*head_dim) -- last token only.
                captured[layer_idx] = inputs[0][0, -1].detach().to("cpu", torch.float32)
            return hook
        handles = [get_o_proj(llm.model, l).register_forward_pre_hook(make_hook(l)) for l in range(n_layers)]
    else:
        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                # output: (1, seq, num_heads*head_dim) -- last token only.
                captured[layer_idx] = output[0, -1].detach().to("cpu", torch.float32)
            return hook
        handles = [get_q_proj(llm.model, l).register_forward_hook(make_hook(l)) for l in range(n_layers)]

    head_wise_rows = []
    try:
        for row in progress(rows, desc=desc, ncols=100):
            input_ids = llm.tokenizer(row.prompt, return_tensors="pt").input_ids.to(llm.device)
            llm.model(input_ids)
            layer_vecs = torch.stack(captured, dim=0)  # (L, H*D_head)
            head_wise_rows.append(layer_vecs.reshape(n_layers, n_heads, head_dim).numpy())
    finally:
        for h in handles:
            h.remove()

    return ActivationBatch(
        head_wise=np.stack(head_wise_rows, axis=0),
        question_idx=np.array([r.question_idx for r in rows], dtype=np.int64),
        labels=np.array([r.label for r in rows], dtype=np.int64),
    )


def save_activations(path, batch: ActivationBatch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        head_wise=batch.head_wise,
        question_idx=batch.question_idx,
        labels=batch.labels,
    )


def load_activations(path) -> ActivationBatch:
    data = np.load(path)
    return ActivationBatch(
        head_wise=data["head_wise"],
        question_idx=data["question_idx"],
        labels=data["labels"],
    )
