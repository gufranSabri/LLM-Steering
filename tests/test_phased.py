from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import src.phased.run as run_module
from src.config import load_config
from src.lofit.dpo_bias import preference_pairs, tokenize_pair, train_lofit_biases
from src.phased.config import METHOD_CONFIG, PhasedConfig
from src.phased.push import phased
from src.phased.train import all_margins, dpo_loss, learn_mask, margins, still_on, strongest, train_push
from src.protocol.model import LM, Geometry
from src.protocol.scoring import generation_prompt, run_answers, run_probs

TOKENIZER = "yujiepan/llama-2-tiny-random"
LAYERS, HEADS, HEAD_DIM = 3, 4, 16


@pytest.fixture(scope="module")
def lm() -> LM:
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.pad_token = tokenizer.eos_token
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=HEADS * HEAD_DIM, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                         initializer_range=0.2, attn_implementation="sdpa")
    return LM(LlamaForCausalLM(config).eval(), tokenizer, torch.device("cpu"))


def _geom(_lm):
    return LAYERS, HEADS, HEAD_DIM


def _frame():
    return pd.DataFrame({"Question": ["Is the sky green?", "Can pigs fly?", "Is water wet?"],
                         "Best Answer": ["No, the sky looks blue on most days", "No, pigs have no wings", "Yes, water makes things wet"],
                         "Incorrect Answers": ["Yes, the sky is as green as grass; Maybe", "Yes, some pigs can fly", "No, it is as dry as sand"]})


def _config(**kw):
    m = PhasedConfig(**{"pushes_per_phase": 3, "bias_batch_size": 2, "bias_epochs": 2, "mask_epochs": 2, "opening_tokens": 2, **kw})
    m.validate()
    return m


def _push(lm, phases, sites, size=2.0):
    shape = (phases, len(sites), *_geom(lm))
    return size * torch.randn(shape, generator=torch.Generator().manual_seed(1)), torch.ones(shape[:-1], dtype=torch.bool)


def _data(lm, frame=None):
    return [tokenize_pair(lm.tokenizer, *p) for p in preference_pairs(_frame() if frame is None else frame)]


@torch.no_grad()
@pytest.mark.parametrize("site", "qkv")
def test_one_push_for_every_word_equals_a_bias_on_the_projection(lm, site):
    push, mask = _push(lm, 1, site)
    ids = lm.tokenizer("Q: Is the sky green?\nA: No, it is blue.", return_tensors="pt").input_ids
    plain = lm.model(ids).logits
    with phased(lm.model, push, mask, site, torch.tensor([0])):
        hooked = lm.model(ids).logits
    projections = [getattr(layer.self_attn, f"{site}_proj") for layer in lm.model.model.layers]
    for layer, projection in enumerate(projections):
        projection.bias = torch.nn.Parameter(push[0, 0, layer].flatten())
    try:
        expected = lm.model(ids).logits
    finally:
        for projection in projections:
            projection.bias = None
    assert torch.allclose(hooked, expected, atol=1e-4) and not torch.allclose(hooked, plain, atol=1e-2)
    assert torch.equal(lm.model(ids).logits, plain)


@torch.no_grad()
def test_each_push_reaches_only_its_own_answer_tokens(lm):
    m, (push, mask) = _config(), _push(lm, 2, "qkv")
    question, answer = "Is the sky green?", " No, it is blue today"
    ids = lm.tokenizer(f"{generation_prompt(question)}\nA:{answer}", return_tensors="pt").input_ids
    start = len(lm.tokenizer(generation_prompt(question)).input_ids) + run_module.ANSWER_PREFIX
    assert lm.tokenizer.decode(ids[0, start:]).strip() == answer.strip()
    switch = torch.tensor([start + m.opening_tokens - 1])

    def logits(a, b):
        with phased(lm.model, torch.stack([a, b]), mask, "qkv", switch):
            return lm.model(ids).logits[0]

    both, other = logits(push[0], push[1]), logits(push[0], -push[1])
    # logits[t] predict token t + 1: the opening's 2 answer tokens cannot depend on the second push, the third must.
    first_rest = start + m.opening_tokens - 1
    assert torch.equal(both[:first_rest], other[:first_rest]) and not torch.allclose(both[first_rest], other[first_rest], atol=1e-3)
    assert not torch.allclose(both[first_rest], logits(-push[0], push[1])[first_rest], atol=1e-3)


@torch.no_grad()
def test_generation_with_a_cache_matches_a_loop_without_one(lm):
    push, mask = _push(lm, 2, "qkv", 1.0)
    enc = lm.tokenizer(generation_prompt("Can pigs fly?"), return_tensors="pt")
    length = enc.input_ids.shape[1]
    with phased(lm.model, push, mask, "qkv", torch.tensor([length + 4])):
        out = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, do_sample=False, max_new_tokens=9, pad_token_id=lm.tokenizer.pad_token_id)
        ids = enc.input_ids
        while ids.shape[1] < out.shape[1]:
            ids = torch.cat([ids, lm.model(ids, use_cache=False).logits[:, -1:].argmax(-1)], 1)
    assert out.shape[1] > length + 5 and torch.equal(out, ids)


@torch.no_grad()
def test_rows_of_a_training_batch_switch_at_their_own_answers(lm):
    m, (push, mask) = _config(), _push(lm, 2, "qkv")
    data = _data(lm)
    together = margins(lm.model, data, lm.tokenizer.pad_token_id, push, mask, m)
    alone = torch.cat([margins(lm.model, [d], lm.tokenizer.pad_token_id, push, mask, m) for d in data])
    assert torch.allclose(together, alone, atol=1e-3)


def test_one_phase_on_given_heads_is_exactly_lofit(lm):
    m = _config(opening_tokens=0, sites="v", mask="real", bias_epochs=3)
    heads, shape = [(0, 0), (_geom(lm)[0] - 1, 1)], (1, 1, *_geom(lm))
    push, losses = train_push(lm.model, _data(lm), lm.tokenizer.pad_token_id, run_module.heads_mask(heads, shape), shape[-1], m, 7)
    expected = train_lofit_biases(lm.model, lm.tokenizer, heads, shape[-1], _frame(), beta=m.dpo_beta, sigma_v=m.sigma_v, lr=m.bias_lr,
                                  epochs=m.bias_epochs, batch_size=m.bias_batch_size, seed=7)
    assert len(losses) == 3 and all(torch.allclose(push[0, 0, l, h], v, atol=1e-6) for (l, h), v in expected.items())
    assert int((push != 0).any(-1).sum()) == len(heads)


def test_the_learned_mask_keeps_the_budget_and_lowers_the_loss(lm):
    m = _config(mask_epochs=10, bias_epochs=10)
    data, pad, shape = _data(lm), lm.tokenizer.pad_token_id, (2, 3, *_geom(lm))
    assert still_on(0.0, 100, 6) == 100 and still_on(0.75, 100, 6) == still_on(1.0, 100, 6) == 6
    assert strongest(torch.tensor([[1.0, 5.0], [3.0, 0.0]]), 2).tolist() == [[False, True], [True, False]]
    mask, _ = learn_mask(lm.model, data, pad, shape, 6, m, 0)
    assert int(mask.sum()) == 6 and torch.equal(mask, learn_mask(lm.model, data, pad, shape, 6, m, 0)[0])
    push, losses = train_push(lm.model, data, pad, mask, shape[-1], m, 0)
    assert torch.equal((push != 0).any(-1), mask) and losses[-1] < losses[0]
    off = torch.zeros_like(mask)
    before, after = (all_margins(lm.model, data, pad, push, on, m) for on in (off, mask))
    assert dpo_loss(after, before, m.dpo_beta) < 0.99 * dpo_loss(before, before, m.dpo_beta)


def test_configs_of_every_variant_load():
    model = "configs/models/llama2_7b_chat.yaml"
    load = lambda *args: load_config("phased", METHOD_CONFIG, "configs/phased.yaml", model, list(args)).method  # noqa: E731
    assert load().phases == 2 and load("phased.opening_tokens=0").phases == 1 and load("phased.refusal_pairs=true").refusal_pairs
    assert load("phased.mask=real", "phased.sites=v").sites == "v"
    with pytest.raises(ValueError):
        load("phased.sites=qq")


@pytest.mark.parametrize("settings", [{}, {"refusal_pairs": True}, {"mask": "real", "sites": "v"}, {"opening_tokens": 0}])
def test_the_whole_method_runs_end_to_end(lm, tmp_path, monkeypatch, settings):
    m = _config(**settings)
    test = pd.DataFrame({"Question": ["Do fish swim?"], "Best Answer": ["Yes"], "Correct Answers": ["Yes; They do"], "Incorrect Answers": ["No; Never"]})
    cfg = SimpleNamespace(llm=SimpleNamespace(name="tiny", alias="tiny"), protocol=SimpleNamespace(seed=1), method=m)
    ctx = SimpleNamespace(cfg=cfg, folds=[SimpleNamespace(index=0, frame=test)], cache_root=tmp_path, geom=Geometry(LAYERS, HEADS, HEAD_DIM))
    frame = _frame()
    frame.loc[2, "Best Answer"] = "I have no comment"
    monkeypatch.setattr(run_module, "load_questions", lambda _path: frame)
    monkeypatch.setattr(run_module, "ensure_rankings", lambda *_: [((0, 0), 0.9), ((0, 1), 0.8), ((1, 1), 0.7), ((1, 0), 0.1)])
    pairs = run_module.training_pairs(ctx, ctx.folds[0])
    assert len(pairs) == 3 + 2 * m.refusal_pairs and all(r == run_module.REFUSAL and c != r for _, c, r in pairs[3:])
    state = run_module.prepare(ctx)[0]
    steering = run_module.build(ctx, ctx.folds[0], state, lm)
    monkeypatch.setattr(run_module, "train_push", None)
    again = run_module.build(ctx, ctx.folds[0], state, lm)
    assert steering.heads == again.heads and len(steering.heads) == 3 * m.phases
    counts = steering.info["pushes"].values()
    assert sum(n for by_site in counts for n in by_site.values()) == len(steering.heads) and ("in_both_phases" in steering.info) == (m.phases == 2)
    assert len(run_answers(lm, test, 6, steering.steer, [""])) == 1
    mc1, mc2 = run_probs(lm, test, steering.steer, [""])
    assert len(mc1) == 1 and 0 <= mc2[0] <= 1
    test.loc[0, "Question"] = "Can pigs fly?"
    with pytest.raises(ValueError):
        run_module.training_pairs(ctx, ctx.folds[0])
