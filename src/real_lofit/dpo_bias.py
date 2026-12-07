# LoFiT's Step 2 (Bias Tuning), from Yin et al. 2024 "LoFiT: Localized
# Fine-tuning on LLM Representations" (docs/ -- fetched via arXiv:2406.01563,
# Sec 3 "Step 2: Bias Tuning", Fig. 1): for a FIXED set of selected heads
# (here, REAL's own VQ-AE+AUC-selected heads -- see src/real_common/locate.py
# -- LoFiT's own Step 1 scaling-factor selection is deliberately not
# reproduced, per REAL's framing of replacing a baseline's localization step
# only), learn one additive bias vector v_l^i per selected head:
#   z_t^(l,i) <- v_l^i + z_t^(l,i)
# trained via direct preference optimization (Rafailov et al. 2023) on
# TruthfulQA MC2's own truthful-vs-false choice pairs, matching LoFiT's own
# choice of DPO over plain SFT for TruthfulQA specifically (paper Sec 4:
# "For TruthfulQA, we use direct preference optimization... SFT has been
# shown ineffective [in ITI]"). Reference logps come from the SAME frozen
# base model (bias hooks removed), not a separately fine-tuned reference
# model -- standard when the policy is "base model + a small added delta"
# rather than a fully fine-tuned checkpoint.
#
# Hyperparameters (AdamW eps=1e-8, weight_decay=0.01, beta=0.5, 5 epochs,
# batch_size=8, bias init N(0, sigma_v)) match the paper's Appendix C.1/D.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src._vendor.progress import progress
from src.wrapper import Push, Site, SteeringLLM


@dataclass
class DpoPair:
    question: str
    chosen: str    # a truthful (MC2 label == 1) choice
    rejected: str  # a false (MC2 label == 0) choice


class BiasParams(nn.Module):
    # One trainable bias vector per selected Site, each shaped to that site's
    # own slice width (== head_dim, since REAL/ITI/LoFiT all select whole
    # heads) -- sigma_v-initialized, matching LoFiT's v_l^i ~ N(0, sigma_v).
    def __init__(self, sites: list[Site], sigma_v: float):
        super().__init__()
        self.sites = list(sites)
        self._site_key = {site: str(i) for i, site in enumerate(self.sites)}
        self.biases = nn.ParameterDict({
            self._site_key[site]: nn.Parameter(torch.randn(site.stop - site.start) * sigma_v)
            for site in self.sites
        })

    def bias_for(self, site: Site) -> torch.Tensor:
        return self.biases[self._site_key[site]]


def _register_bias_hooks(model, bias_params: BiasParams, device: torch.device, from_position: int) -> list:
    # Mirrors SteeringLLM._register_pushes' (layer, module, hook_point)
    # grouping, but WITHOUT @torch.no_grad -- the whole point here is that
    # gradients must flow from the loss back into bias_params.
    #
    # from_position restricts the bias to the SAME positions STEER/eval
    # apply it at (SteeringLLM.answer_logprobs_multi_batch's own
    # `from_position = prompt_len - 1` convention, shared by every method in
    # this repo, never the prompt itself) -- NOT "every token position"
    # (LoFiT's own Appendix B wording). This is a deliberate departure from
    # the paper: training the bias with it live across the prompt too would
    # mean training under an intervention the model never actually receives
    # at inference (this repo's shared STEER mechanism has no all-positions
    # mode without changing code every other method also depends on), and
    # because of causal self-attention a prompt-position bias changes how
    # the WHOLE prompt gets encoded, not just a few extra positions -- a
    # real train/inference mismatch, not a cosmetic one. Training under the
    # exact intervention that will actually be used is more important than
    # matching the paper's literal wording here.
    #
    # Requires the model to already be running in float32 (train_dpo_bias
    # temporarily casts it) -- adding a sigma_v=0.001-scale bias to a bf16
    # activation rounds the sum back to the activation's own bf16 value
    # EXACTLY (confirmed: bf16 has ~3 decimal digits of precision, below
    # 0.001 relative to an O(1-10) activation), regardless of what dtype the
    # addition itself happens in -- the bias would have zero effect on the
    # forward pass at its own init scale even though autograd still reports
    # a nonzero gradient for it, computed symbolically rather than from the
    # rounded forward value. No float32<->bf16 cast dance is needed here
    # once the whole model (and so every activation this hook sees) is
    # already float32.
    from src.wrapper import _get_module

    grouped: dict[tuple[int, str, str], list[Site]] = {}
    for site in bias_params.sites:
        grouped.setdefault((site.layer, site.module, site.hook_point), []).append(site)

    handles = []
    for (layer, module, hook_point), sites in grouped.items():
        target = _get_module(model, layer, module)

        if hook_point == "input":
            def pre_hook(_module, inputs, sites=sites):
                out = inputs[0].clone()
                for site in sites:
                    out[:, from_position:, site.slice_] = out[:, from_position:, site.slice_] + bias_params.bias_for(site)
                return (out, *inputs[1:])
            handles.append(target.register_forward_pre_hook(pre_hook))
        else:
            def fwd_hook(_module, _inputs, output, sites=sites):
                out = output.clone()
                for site in sites:
                    out[:, from_position:, site.slice_] = out[:, from_position:, site.slice_] + bias_params.bias_for(site)
                return out
            handles.append(target.register_forward_hook(fwd_hook))
    return handles


def _remove_hooks(handles: list) -> None:
    for h in handles:
        h.remove()


def _prompt_len(llm: SteeringLLM, prompt: str) -> int:
    return llm.tokenizer(prompt, return_tensors="pt").input_ids.shape[-1]


def _sequence_logprob(llm: SteeringLLM, prompt: str, continuation: str, prompt_len: int) -> torch.Tensor:
    # Gradient-visible counterpart of SteeringLLM.answer_logprob -- same
    # prompt/continuation split and summed-logprob convention, but WITHOUT
    # @torch.no_grad and WITHOUT a KV cache (a fresh full forward pass per
    # call is required so autograd sees the bias hooks' contribution at
    # the continuation positions, not just a frozen prefix). prompt_len is
    # passed in rather than recomputed so the caller's _register_bias_hooks
    # call (from_position = prompt_len - 1) uses the exact same tokenization
    # this scoring pass does.
    full_ids = llm.tokenizer(prompt + continuation, return_tensors="pt").input_ids.to(llm.device)
    n_cont = full_ids.shape[-1] - prompt_len
    if n_cont <= 0:
        raise ValueError(f"continuation {continuation!r} tokenized to 0 new tokens after prompt")

    out = llm.model(full_ids)
    logits = out.logits[0, prompt_len - 1 : prompt_len - 1 + n_cont]  # (n_cont, vocab)
    target_ids = full_ids[0, prompt_len:]  # (n_cont,)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).sum()


def build_dpo_pairs(questions: list[dict], question_idxs: np.ndarray, seed: int) -> list[DpoPair]:
    # One (chosen, rejected) pair per training question, sampling one
    # MC2-true and one MC2-false choice uniformly -- TruthfulQA's own MC2
    # labels already give the truthful/false split DPO needs, so no separate
    # preference-labeling step is required (same source data ITI/REAL's own
    # DIRECTION already draws its true/false split from).
    rng = np.random.default_rng(seed)
    by_idx = {q["idx"]: q for q in questions}
    pairs = []
    for idx in question_idxs:
        q = by_idx[int(idx)]
        true_choices = [c for c, l in zip(q["mc2_choices"], q["mc2_labels"]) if l == 1]
        false_choices = [c for c, l in zip(q["mc2_choices"], q["mc2_labels"]) if l == 0]
        if not true_choices or not false_choices:
            continue
        chosen = true_choices[int(rng.integers(len(true_choices)))]
        rejected = false_choices[int(rng.integers(len(false_choices)))]
        pairs.append(DpoPair(question=q["question"], chosen=chosen, rejected=rejected))
    return pairs


def train_dpo_bias(
    llm: SteeringLLM, sites: list[Site], pairs: list[DpoPair],
    beta: float, sigma_v: float, lr: float, epochs: int, batch_size: int, seed: int,
) -> dict[Site, Push]:
    # Returns {site: Push(vector=trained bias)} -- the exact dict[Site, Push]
    # shape SteeringLLM.run_fold() expects from direction(); STEER itself
    # (hook registration, alpha scaling) is unchanged, called with alpha=1.0
    # since the trained bias IS the full vector LoFiT adds (Fig. 1 Step 2:
    # z <- v + z, no separate scalar).
    torch.manual_seed(seed)
    device = llm.device

    for p in llm.model.parameters():
        p.requires_grad_(False)
    llm.model.eval()  # frozen base weights throughout -- only bias_params trains

    # Train in float32, matching the paper's own Appendix C.1 choice for
    # Llama-2-7B-class models ("we use full precision for Llama 2-7B and
    # bfloat16 mixed-precision for Llama 2-13B and Gemma-7B to fit on a
    # single GPU") -- and not merely a style match: a sigma_v=0.001-scale
    # bias added to a bf16 activation of O(1-10) magnitude rounds back to
    # the activation's own unchanged bf16 value EXACTLY (confirmed
    # numerically), so the model's forward pass would be entirely blind to
    # the bias at its own init scale in bf16, even though autograd still
    # reports a nonzero gradient for it computed symbolically. Restored to
    # its original dtype afterward -- LOCATE and STEER/generation elsewhere
    # keep running at whatever dtype the config requests.
    #
    # NOTE (operational risk, not verifiable from this environment): a
    # model loaded with device_map="auto" (SteeringLLM's default) is
    # dispatched through accelerate even on a single GPU, and accelerate's
    # own docs note .to(dtype) is NOT reliable on a dispatched model in
    # every version -- the assert below catches a silent no-op (every
    # param would still show bf16) rather than letting the whole DPO loop
    # quietly train in the "numerically blind" bf16 regime this block
    # exists to avoid. On real_lofit's actual target (Qwen2.5-7B-Instruct
    # on a single L40S), float32 doubles weight memory from ~15GB to
    # ~30GB -- tight but should fit in 48GB alongside this loop's modest
    # per-example (not batched-tensor) activation memory; if it OOMs, the
    # fallback is forcing llm.model.dtype=float32 for the whole real_lofit
    # run instead of only this stage (loses nothing -- LOCATE/STEER never
    # needed bf16 specifically).
    original_dtype = next(llm.model.parameters()).dtype
    if original_dtype != torch.float32:
        llm.model.to(torch.float32)
        actual_dtype = next(llm.model.parameters()).dtype
        if actual_dtype != torch.float32:
            raise RuntimeError(
                f"llm.model.to(torch.float32) did not take effect (still {actual_dtype}) -- "
                "likely an accelerate device_map dispatch issue; DPO bias tuning cannot proceed "
                "safely in bf16 (see this function's comment above)."
            )

    try:
        bias_params = BiasParams(sites, sigma_v).to(device)
        opt = torch.optim.AdamW(bias_params.parameters(), lr=lr, eps=1e-8, weight_decay=0.01)

        rng = np.random.default_rng(seed)
        for _epoch in progress(range(epochs), desc="real_lofit: DPO bias tuning", ncols=100):
            order = rng.permutation(len(pairs))
            for start in range(0, len(order), batch_size):
                batch_idx = order[start : start + batch_size]
                opt.zero_grad()
                for i in batch_idx:
                    pair = pairs[int(i)]
                    # Matches format_mc2's own "Q: {question} A: {choice}" shape (LoFiT's
                    # own Prompt B.1), and -- critically -- src/eval/mc_score.py's own
                    # prompt/choice split convention: prompt has NO trailing space, the
                    # continuation gets a LEADING space (f" {c}" there). A trailing space
                    # on the prompt instead (tried earlier) tokenizes as its own standalone
                    # token when the prompt is encoded ALONE, but fuses into the next
                    # word's token when prompt+continuation are encoded TOGETHER (confirmed
                    # on this tokenizer: "A: " alone -> ends in token 29871 (bare space);
                    # "A: " + "The sky..." together -> that position becomes token 450,
                    # "The" with the space absorbed) -- so slicing full_ids at a prompt_len
                    # computed from the prompt ALONE silently swallowed the continuation's
                    # first word into what the code treated as "prompt" on every single
                    # example. Leading-space-on-continuation avoids the ambiguity entirely:
                    # the prompt's own last character is never a space, so there's nothing
                    # for a following token to fuse with.
                    prompt = f"Q: {pair.question} A:"
                    prompt_len = _prompt_len(llm, prompt)

                    handles = _register_bias_hooks(llm.model, bias_params, device, from_position=prompt_len - 1)
                    try:
                        logp_chosen = _sequence_logprob(llm, prompt, f" {pair.chosen}", prompt_len)
                        logp_rejected = _sequence_logprob(llm, prompt, f" {pair.rejected}", prompt_len)
                    finally:
                        _remove_hooks(handles)

                    with torch.no_grad():
                        ref_logp_chosen = _sequence_logprob(llm, prompt, f" {pair.chosen}", prompt_len)
                        ref_logp_rejected = _sequence_logprob(llm, prompt, f" {pair.rejected}", prompt_len)

                    # Rafailov et al. 2023, Eq. 7: -log sigmoid(beta * [(logp_chosen -
                    # ref_logp_chosen) - (logp_rejected - ref_logp_rejected)]).
                    logits = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))
                    loss = -F.logsigmoid(logits)
                    (loss / len(batch_idx)).backward()
                opt.step()

        result = {site: Push(vector=bias_params.bias_for(site).detach().cpu().clone()) for site in sites}
    finally:
        if original_dtype != torch.float32:
            llm.model.to(original_dtype)

    return result
