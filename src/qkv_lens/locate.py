# LOCATE: per INSTANCE, not global like ITI. For each test question: generate
# the unsteered response while capturing its own Q/K activations (capture_all
# already does both generation and capture in one pass), build the field the
# trained detector expects, run Integrated Gradients through the detector to
# get a (T_generated, L, M) saliency map, collapse T (first/last/average),
# then pick the top-K (layer, head) locations by saliency magnitude.
#
# make_locate(...) returns locate(llm) -> {question_idx: (list[Site], str)},
# a dict instead of ITI's flat list[Site] -- SteeringLLM.run_fold() branches
# on this return type (dict = per-instance, recomputed fresh for every
# question; list = global, same sites reused for every question). The str is
# this question's unsteered response, already generated here to get its
# activations -- run_fold reuses it instead of generating it a second time.

from __future__ import annotations

import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import capture_all, left_pad_batch, read_geometry
from src.qkv_lens.utils.attribution import attribution_field
from src.qkv_lens.utils.detector import Detector
from src.qkv_lens.utils.saliency import collapse_tokens, pick_o_proj_sites, pick_qkv_sites
from src.wrapper import Site


def make_locate(
    detector: Detector,
    questions: list[dict],
    test_idxs,
    format_prompt_fn,
    top_k: int,
    collapse: str = "average",
    site_mode: str = "o_proj",
    max_new_tokens: int = 50,
):
    by_idx = {q["idx"]: q for q in questions}

    def locate(llm) -> dict[int, tuple[list[Site], str]]:
        geom = read_geometry(llm.model)
        device = llm.device
        detector.model.to(device)

        out: dict[int, tuple[list[Site], str]] = {}
        for i in progress(list(test_idxs), desc="qkv_lens locate", ncols=100):
            q = by_idx[int(i)]
            prompt = format_prompt_fn(q)
            input_ids, attention_mask = left_pad_batch(
                [llm.tokenizer(prompt, return_tensors="pt").input_ids[0]],
                llm.tokenizer.pad_token_id, device,
            )
            (activations, gen_ids), = capture_all(
                llm.model, input_ids, max_new_tokens=max_new_tokens,
                eos_token_id=llm.tokenizer.eos_token_id, attention_mask=attention_mask,
            )
            unsteered_text = llm.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            # Drop row 0 (the prompt's last position) -- the detector was
            # trained with model.token_rows="generated", generated tokens only.
            q_raw = activations["Q"][1:].unsqueeze(0).to(device)  # (1, T, L, D_q)
            k_raw = activations["K"][1:].unsqueeze(0).to(device)  # (1, T, L, D_kv)
            if q_raw.shape[1] == 0:
                out[int(i)] = ([], unsteered_text)
                continue

            field = detector.build_field({"Q": q_raw[0], "K": k_raw[0]})  # (T, C, L, M)
            saliency_tlm, _prob = attribution_field(detector.model, field.to(device))  # (T, L, M)
            saliency_lm = collapse_tokens(saliency_tlm.cpu(), collapse)  # (L, M)

            if site_mode == "o_proj":
                sites = pick_o_proj_sites(saliency_lm, top_k, geom)
            elif site_mode == "qkv":
                sites = pick_qkv_sites(saliency_lm, top_k, geom)
            else:
                raise ValueError(f"site_mode must be 'o_proj' or 'qkv', got {site_mode!r}")

            out[int(i)] = (sites, unsteered_text)

        return out

    return locate
