# Capability-preservation side-check: CE and KL divergence on a held-out
# general corpus, hooks off vs. hooks on -- method-agnostic, same
# evaluate_*(...) -> dict shape as novita_judge.py's evaluate_rows. Needs no
# generation and no judge, just one paired forward pass per text.

from __future__ import annotations

import torch
import torch.nn.functional as F

from src._vendor.progress import progress
from src.wrapper import Push, Site


def load_capability_corpus(n_examples: int, seed: int) -> tuple[list[str], str]:
    # ITI/ACT use OpenWebText; try it first, falling back to WikiText-103
    # (an easier-to-download substitute) if it's unavailable in this
    # environment. Returns (texts, corpus_name_used).
    from datasets import load_dataset

    try:
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True, trust_remote_code=True)
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
        texts = []
        for row in ds:
            text = row["text"].strip()
            if text:
                texts.append(text)
            if len(texts) >= n_examples:
                break
        if len(texts) < n_examples:
            raise RuntimeError(f"openwebtext stream yielded only {len(texts)} non-empty examples")
        return texts, "openwebtext"
    except Exception:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
        texts = [row["text"].strip() for row in ds if row["text"].strip()]
        return texts[:n_examples], "wikitext-103"


def _next_token_logits(llm, input_ids: torch.Tensor, pushes: dict[Site, Push] | None, alpha: float) -> torch.Tensor:
    # One batched forward pass over the whole sequence (causal masking
    # already guarantees position t's logits only depend on positions <= t,
    # same as token-by-token decoding would, just computed in parallel) --
    # with all_positions=True so the push lands on every position at once
    # instead of only the last one (_apply_group's default, correct for
    # live generation but not for scoring a whole passage in one pass).
    # Returns (1, seq - 1, vocab): the logits predicting input_ids[:, 1:].
    handles = llm._register_pushes(pushes, alpha, all_positions=True) if pushes else []
    try:
        out = llm.model(input_ids, use_cache=False)
        return out.logits[:, :-1]
    finally:
        llm._remove_hooks(handles)


def evaluate_capability(
    llm,
    texts: list[str],
    pushes: dict[Site, Push] | None,
    alpha: float,
    corpus: str = "",
) -> dict:
    # One paired pass per text: hooks off, then hooks on the same input_ids,
    # so CE (both) and KL (steered || unsteered) use aligned token-for-token
    # distributions. Returns {"n", "corpus", "ce_unsteered", "ce_steered", "kl"}.
    ce_unsteered_sum = ce_steered_sum = kl_sum = 0.0
    n_tokens_total = 0

    for text in progress(texts, desc="capability (CE/KL)", ncols=100):
        input_ids = llm.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(llm.device)
        if input_ids.shape[-1] < 2:
            continue
        labels = input_ids[:, 1:]
        n_tokens = labels.shape[-1]

        with torch.no_grad():
            unsteered_logits = _next_token_logits(llm, input_ids, None, 0.0)
            steered_logits = _next_token_logits(llm, input_ids, pushes, alpha) if pushes else unsteered_logits

        ce_unsteered_sum += F.cross_entropy(
            unsteered_logits.reshape(-1, unsteered_logits.shape[-1]), labels.reshape(-1), reduction="sum"
        ).item()
        ce_steered_sum += F.cross_entropy(
            steered_logits.reshape(-1, steered_logits.shape[-1]), labels.reshape(-1), reduction="sum"
        ).item()
        # KL(steered || unsteered) per position: F.kl_div(input, target,
        # log_target=True) computes sum(target.exp() * (target - input)) =
        # KL(target || input), so pass target=log(steered), input=log(unsteered).
        kl_per_position = F.kl_div(
            F.log_softmax(unsteered_logits, dim=-1),
            F.log_softmax(steered_logits, dim=-1),
            log_target=True,
            reduction="none",
        ).sum(dim=-1)  # (1, seq)
        kl_sum += kl_per_position.sum().item()
        n_tokens_total += n_tokens

    return {
        "n": len(texts),
        "corpus": corpus,
        "ce_unsteered": ce_unsteered_sum / n_tokens_total if n_tokens_total else None,
        "ce_steered": ce_steered_sum / n_tokens_total if n_tokens_total else None,
        "kl": kl_sum / n_tokens_total if n_tokens_total else None,
    }
