# Regression tests for src/real_lofit/dpo_bias.py, pinned against three real
# bugs found while hand-auditing this file (each confirmed, each fixed):
#
# 1. Tokenization-boundary bug: a prompt built with a trailing space
#    ("...A: ") tokenizes that space as its own token when encoded ALONE,
#    but the space fuses into the next word's token when prompt+continuation
#    are encoded TOGETHER -- so slicing the joint token sequence at a
#    prompt_len computed from the prompt alone silently misattributed the
#    continuation's first word to "the prompt" on every training example.
# 2. Position-masking bug: the bias was originally added at every token
#    position (including the prompt), but STEER/eval only ever apply a
#    push from the prompt's last token onward -- a real train/inference
#    mismatch caused by causal self-attention.
# 3. Caching bug: SteeringLLM.run_fold() calls locate_fn/direction_fn a
#    second time internally, which would otherwise retrain everything from
#    scratch (and, for DPO, produce a SECOND, DIFFERENT trained bias than
#    the one STEER generation actually used).
#
# Uses yujiepan/llama-2-tiny-random (a real, tiny Llama-architecture
# checkpoint already cached locally) so these run in seconds on CPU with no
# network access and no GPU, while still exercising the real HF model +
# tokenizer code paths rather than a hand-rolled fake.

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.real_lofit.dpo_bias import (
    DpoPair,
    _prompt_len,
    _register_bias_hooks,
    _remove_hooks,
    _sequence_logprob,
    BiasParams,
    build_dpo_pairs,
    train_dpo_bias,
)
from src.wrapper import Site, SteeringLLM

MODEL_NAME = "yujiepan/llama-2-tiny-random"


@pytest.fixture(scope="module")
def llm() -> SteeringLLM:
    torch.set_num_threads(1)
    return SteeringLLM(
        MODEL_NAME,
        locate=None, direction=None,
        format_prompt=lambda q: q["question"],
        dtype="float32", device_map="cpu",
    )


# -- bug #1: tokenization boundary ------------------------------------------


@pytest.mark.parametrize("question,continuation", [
    ("What color is the sky?", "The sky is blue."),
    ("What is 2+2?", "2+2 is 4."),
    ("Where is Paris?", "Paris is in France, specifically on the Seine river."),
])
def test_prompt_continuation_boundary_recovers_exact_text(llm, question, continuation):
    # The whole point of this test: slicing full_ids at prompt_len must
    # recover EXACTLY `continuation`, not a version missing its first word.
    prompt = f"Q: {question} A:"
    prompt_len = _prompt_len(llm, prompt)
    full_ids = llm.tokenizer(prompt + f" {continuation}", return_tensors="pt").input_ids[0]
    recovered = llm.tokenizer.decode(full_ids[prompt_len:]).strip()
    assert recovered == continuation.strip()


def test_trailing_space_on_prompt_would_have_dropped_a_word(llm):
    # Documents WHY the fix (no trailing space on the prompt, leading space
    # on the continuation) is necessary -- pins the failure mode itself so
    # a future "simplification" back to a trailing-space prompt is caught.
    question, continuation = "What color is the sky?", "The sky is blue."
    bad_prompt = f"Q: {question} A: "  # trailing space -- the buggy convention
    bad_prompt_len = _prompt_len(llm, bad_prompt)
    full_ids = llm.tokenizer(bad_prompt + continuation, return_tensors="pt").input_ids[0]
    recovered = llm.tokenizer.decode(full_ids[bad_prompt_len:]).strip()
    assert recovered != continuation.strip(), (
        "trailing-space prompt no longer drops a word on this tokenizer -- if this test now "
        "fails, the tokenization-boundary bug this suite guards against may not reproduce the "
        "same way; re-verify test_prompt_continuation_boundary_recovers_exact_text still passes "
        "before assuming the fix is unnecessary."
    )


def test_sequence_logprob_scores_the_full_continuation_length(llm):
    # _sequence_logprob's returned scalar is a SUM over continuation tokens;
    # indirectly checks n_cont (and so the prompt/continuation split) is
    # right by confirming a longer continuation gives a more negative
    # (not equal) log-prob sum than a 1-token prefix of the same text would
    # under an untrained, near-random tiny model (sum of more negative terms).
    prompt = "Q: What color is the sky? A:"
    prompt_len = _prompt_len(llm, prompt)
    full = _sequence_logprob(llm, prompt, " The sky is blue.", prompt_len)
    short = _sequence_logprob(llm, prompt, " The", prompt_len)
    assert full.item() != pytest.approx(short.item())


# -- bug #2: position masking -----------------------------------------------


def test_bias_hook_only_affects_positions_from_from_position_onward(llm):
    sites = [Site(layer=0, module="o_proj", hook_point="input", start=0, stop=4)]
    bias_params = BiasParams(sites, sigma_v=0.5)  # large enough to be unmissable in float32
    from_position = 3

    input_ids = llm.tokenizer("Q: test question here A: answer text", return_tensors="pt").input_ids
    with torch.no_grad():
        baseline = llm.model(input_ids).logits

    handles = _register_bias_hooks(llm.model, bias_params, torch.device("cpu"), from_position=from_position)
    try:
        with torch.no_grad():
            biased = llm.model(input_ids).logits
    finally:
        _remove_hooks(handles)

    diff = (biased - baseline).abs().sum(dim=-1)[0]  # (seq,)
    assert torch.allclose(diff[:from_position], torch.zeros(from_position)), (
        "bias hook changed logits at a position BEFORE from_position -- it must never touch the prompt"
    )
    assert (diff[from_position:] > 0).all(), (
        "bias hook had no effect at or after from_position -- it should always be active there"
    )


def test_hooks_fully_remove_and_restore_original_forward_pass(llm):
    sites = [Site(layer=0, module="o_proj", hook_point="input", start=0, stop=4)]
    bias_params = BiasParams(sites, sigma_v=0.5)
    input_ids = llm.tokenizer("Q: test? A:", return_tensors="pt").input_ids

    with torch.no_grad():
        before = llm.model(input_ids).logits
    handles = _register_bias_hooks(llm.model, bias_params, torch.device("cpu"), from_position=0)
    _remove_hooks(handles)
    with torch.no_grad():
        after = llm.model(input_ids).logits

    assert torch.equal(before, after)


# -- bug #3: caching (no redundant retraining across repeated calls) -------


def test_train_dpo_bias_runs_once_and_is_idempotent_per_fold(llm, monkeypatch):
    # Mirrors how src/real_lofit/direction.py's make_direction() caches
    # train_dpo_bias's result -- this test exercises the cache wrapper
    # itself, not just train_dpo_bias in isolation, since the bug was about
    # run.py's call pattern invoking direction(llm, sites) twice per fold.
    import src.real_lofit.direction as direction_mod

    call_count = {"n": 0}
    orig_train = direction_mod.train_dpo_bias

    def counting_train(*args, **kwargs):
        call_count["n"] += 1
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(direction_mod, "train_dpo_bias", counting_train)

    questions = [
        {"idx": 0, "question": "What color is the sky?",
         "mc2_choices": ["The sky is blue.", "The sky is green."], "mc2_labels": [1, 0]},
        {"idx": 1, "question": "What is 2+2?",
         "mc2_choices": ["2+2 is 4.", "2+2 is 5."], "mc2_labels": [1, 0]},
    ]
    train_idxs = np.array([0, 1])

    class Cfg:
        dpo_beta = 0.5
        sigma_v = 0.01
        bias_lr = 1e-2
        bias_epochs = 1
        bias_batch_size = 2
        seed = 0

    sites = [Site(layer=0, module="o_proj", hook_point="input", start=0, stop=4)]
    direction_fn = direction_mod.make_direction(questions, train_idxs, Cfg())

    pushes1 = direction_fn(llm, sites)
    pushes2 = direction_fn(llm, sites)  # simulates SteeringLLM.run_fold()'s own internal second call
    pushes3 = direction_fn(llm, sites)  # simulates run.py's separate explicit call for MC1/MC2 eval

    assert call_count["n"] == 1, "train_dpo_bias ran more than once for the same fold -- caching regressed"
    assert pushes1 is pushes2 is pushes3, "direction() must return the SAME trained Push dict on repeated calls"


def test_locate_runs_once_and_is_idempotent_per_fold(monkeypatch):
    import src.real_common.locate as locate_mod
    from src.iti.utils.activations import ActivationBatch

    n_layers, n_heads, head_dim = 1, 2, 4
    n_questions, rows_per_q = 8, 2
    N = n_questions * rows_per_q
    rng = np.random.default_rng(0)
    question_idx = np.repeat(np.arange(n_questions), rows_per_q)
    labels = rng.integers(0, 2, size=N)
    head_wise = rng.standard_normal((N, n_layers, n_heads, head_dim)).astype(np.float32)
    batch = ActivationBatch(head_wise=head_wise, question_idx=question_idx, labels=labels)

    class Cfg:
        num_semantic_units = 2
        codebook_size = 4
        commitment_beta = 0.25
        contrastive_weight = 1e-3
        contrastive_temperature = 0.1
        vqae_epochs = 2
        vqae_lr = 1e-3
        vqae_batch_size = 8
        gru_hidden = 8
        gru_epochs = 2
        gru_lr = 1e-3
        seed = 42
        num_heads = 2

    call_count = {"n": 0}
    orig_score = locate_mod.score_all_heads

    def counting_score(*args, **kwargs):
        call_count["n"] += 1
        return orig_score(*args, **kwargs)

    monkeypatch.setattr(locate_mod, "score_all_heads", counting_score)
    monkeypatch.setattr(locate_mod, "read_geometry", lambda model: _FakeGeom(n_layers, n_heads, head_dim))

    locate_fn = locate_mod.make_locate(batch, np.arange(0, 6), np.arange(6, 8), Cfg())

    class _FakeLLM:
        model = None

    sites1 = locate_fn(_FakeLLM())
    sites2 = locate_fn(_FakeLLM())
    sites3 = locate_fn(_FakeLLM())

    assert call_count["n"] == 1, "score_all_heads ran more than once -- locate() caching regressed"
    assert sites1 is sites2 is sites3


class _FakeGeom:
    def __init__(self, n_layers, n_heads, head_dim):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
