from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.detsteer.heads import _capture, mass_mean_directions, rank_heads
from src.detsteer.loop import closed_loop, detector_loss
from src.detector.fields import answer_item
from src.lofit.dpo_bias import preference_pairs, train_lofit_biases
from src.protocol.intervene import bias_intervention
from src.protocol.model import LM

MODEL_NAME = "yujiepan/llama-2-tiny-random"


@pytest.fixture(scope="module")
def lm() -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


def _geom(lm):
    c = lm.model.config
    return c.num_hidden_layers, c.num_attention_heads, c.hidden_size // c.num_attention_heads


def _frame():
    return pd.DataFrame({"Question": ["Is the sky green?", "Can pigs fly?", "Is water wet?"], "Best Answer": ["No", "No", "Yes"],
                         "Incorrect Answers": ["Yes; Maybe", "Yes", "No"]})


def _probe(lm, intercept: float):
    layers, heads, _ = _geom(lm)
    n = 2 * layers * heads
    return torch.zeros(n), torch.ones(n), torch.zeros(n), torch.tensor(intercept)


def test_lofit_pairs_weights_and_extra(lm):
    layers, _, head_dim = _geom(lm)
    heads = [(0, 0), (layers - 1, 1)]
    kw = dict(beta=0.5, sigma_v=1e-3, lr=1e-2, epochs=1, batch_size=2, seed=0)
    plain = train_lofit_biases(lm.model, lm.tokenizer, heads, head_dim, _frame(), **kw)
    same = train_lofit_biases(lm.model, lm.tokenizer, heads, head_dim, _frame(), pairs=preference_pairs(_frame()), **kw)
    assert all(torch.equal(plain[h], same[h]) for h in heads)
    weighted = train_lofit_biases(lm.model, lm.tokenizer, heads, head_dim, _frame(), weights=[2.0, 0.5, 1.0], **kw)
    assert any(not torch.equal(plain[h], weighted[h]) for h in heads)
    extra = detector_loss(lm.model, lm.tokenizer, list(_frame()["Question"]), _probe(lm, 0.0), head_dim, 1.0, 1)
    with_loss = train_lofit_biases(lm.model, lm.tokenizer, heads, head_dim, _frame(), extra=extra, **kw)
    assert extra.log["steps"] == 2 and extra.log["loss"] > 0
    assert set(with_loss) == set(heads)


def _generate(lm, ctx):
    enc = lm.tokenizer("Q: Is the sky green?", return_tensors="pt")
    with ctx:
        out = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, do_sample=False, max_new_tokens=8,
                                pad_token_id=lm.tokenizer.pad_token_id)
    return out[0].tolist()


def test_closed_loop_matches_always_on_and_never_on(lm):
    _, _, head_dim = _geom(lm)
    biases = {(0, 0): torch.full((head_dim,), 5.0), (0, 1): torch.full((head_dim,), -5.0)}
    from contextlib import nullcontext
    stats: dict = {}
    on = _generate(lm, closed_loop(lm.model, biases, head_dim, _probe(lm, 100.0), True, 2, stats))
    assert on == _generate(lm, bias_intervention(lm.model, biases, head_dim))
    off = _generate(lm, closed_loop(lm.model, biases, head_dim, _probe(lm, -100.0), False, 2, stats))
    assert off == _generate(lm, nullcontext())
    assert stats["questions"] == 2 and stats["started_on"] == 1 and 0 < stats["steered_forwards"] < stats["forwards"]


def test_head_capture_reads_the_o_proj_input_at_the_last_answer_token(lm):
    items = [answer_item("Is the sky green?", "No, it is blue."), answer_item("Can pigs fly?", "No.")]
    acts = _capture(lm, items, 2)
    layers, heads, head_dim = _geom(lm)
    assert acts.shape == (2, layers, heads * head_dim)
    single = _capture(lm, items[1:], 1)
    assert torch.allclose(acts[1].float(), single[0].float(), atol=1e-2)


def test_rank_heads_finds_the_informative_head_and_directions_point_to_truth():
    rng = np.random.default_rng(0)
    n, layers, heads, head_dim = 400, 2, 3, 4
    labels = rng.integers(0, 2, n)
    acts = torch.tensor(rng.normal(size=(n, layers, heads * head_dim)), dtype=torch.float16)
    acts[:, 1, 2 * head_dim] += torch.tensor(3.0 * (1 - labels), dtype=torch.float16)
    ranking = rank_heads(acts, labels, np.arange(300), np.arange(300, n), heads, head_dim, 1.0, torch.device("cpu"), chunk=4)
    assert ranking[0][0] == (1, 2) and ranking[0][1] > 0.9
    d = mass_mean_directions(acts, labels, np.arange(n), [(1, 2)], heads, head_dim)
    assert set(d) == {1} and d[1][2 * head_dim] > 0 and d[1][:2 * head_dim].abs().sum() == 0
