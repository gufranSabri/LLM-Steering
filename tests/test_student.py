from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch import nn

from src.config import load_config
from src.protocol.scoring import answer_prompt, generation_prompt
from src.steer import student as S
from src.steer.mixture import copies, mixed, mixture
from tests.test_push_decomp import MODEL_NAME, QUESTIONS, _alone, _load_lm, _pushes, _shape

ANSWERS = ["No.", "No. It is blue.", "Yes, it is, on most days of the year.", "I have no comment.", "They do."]


@pytest.fixture(scope="module")
def lm():
    return _load_lm()


@pytest.fixture(scope="module")
def rows(lm):
    return mixture(_pushes(lm), "output", True)


def _seqs(lm):
    return [(lm.tokenizer(answer_prompt(q, a)).input_ids, len(lm.tokenizer(generation_prompt(q)).input_ids) - 1) for q, a in zip(QUESTIONS, ANSWERS)]


@torch.no_grad()
def test_recorded_states_are_those_of_each_copy_run_alone(lm, rows):
    parts, seqs = rows[0], _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    logp = S._all_logp(lm.model.lm_head, states.final, states.pushed, 4)
    # Texts are recorded from short to long.
    expected = torch.cat([torch.stack([_alone(lm, torch.tensor([ids]), p)[0, start:] for p in parts], 1) for ids, start in sorted(seqs, key=lambda x: len(x[0]))])
    assert logp.shape == expected.shape and torch.allclose(logp, expected, atol=1e-3)


@torch.no_grad()
def test_the_copies_write_the_same_in_batches_as_one_by_one(lm, rows):
    prompts = [lm.tokenizer(generation_prompt(q)).input_ids for q in QUESTIONS + ["Can cows fly?"]]
    got = S._written(lm, *rows, prompts, S.Settings(record_batch_size=3), 5, "t")
    for prompt, new in zip(prompts, got):
        ids = torch.tensor([prompt])
        with mixed(lm.model, *rows, 0.1, True):
            out = lm.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=5, pad_token_id=lm.tokenizer.pad_token_id)
        out = out[0, len(prompt) :].tolist()
        assert new == (out[: out.index(lm.tokenizer.eos_token_id)] if lm.tokenizer.eos_token_id in out else out)


@torch.no_grad()
@pytest.mark.parametrize("generation", [False, True])
def test_a_perfect_student_gives_the_five_copies_scores(lm, rows, generation):
    parts, weights = rows
    ids = torch.tensor([_seqs(lm)[1][0]])
    states = S.record(lm, parts, [(ids[0].tolist(), 1)], 1, "t", look_back=True)

    class Perfect(nn.Module):
        def forward(self, final, heads, look):
            assert torch.allclose(final[0, 1:], states.final, atol=1e-4) and torch.allclose(heads[0, 1:], states.heads, atol=1e-4) and torch.allclose(look[0, 1:], states.look, atol=1e-4)
            return torch.cat([final[0, :1, None].expand(-1, 4, -1), states.pushed])[None]

    with mixed(lm.model, parts, weights, 0.1, generation):
        expected = lm.model(ids).logits[:, 1:]
    with S.student(lm.model, Perfect(), parts, weights, S.Settings(look_back=True), generation):
        got = lm.model(ids).logits[:, 1:]
    # Words right at the cutoff may fall on either side.
    assert ((got == float("-inf")) == (expected == float("-inf"))).float().mean() > 0.999
    both = got.isfinite() & expected.isfinite()
    assert both.any() and torch.allclose(got[both], expected[both], atol=1e-2)
    assert not lm.model.lm_head._forward_hooks


@pytest.mark.parametrize("net, sets", [("mlp", {}), ("mlp", {"heads": False}), ("diffusion", {}), ("mlp", {"look_back": True}), ("flow", {"look_back": True}),
                                       ("diffusion", {"look_back": True, "head_code": 4}), ("flow", {"look_back": True, "head_code": 4})])
def test_training_gets_closer_to_the_five_copies_and_leaves_the_model_alone(lm, rows, net, sets):
    parts, weights = rows
    states = S.record(lm, parts, _seqs(lm), 2, "t", "look_back" in sets)
    before = lm.model.lm_head.weight.detach().clone()
    s = S.Settings(net=net, **sets, width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
    trained, report = S.fit(lm, states, states, parts, weights, s, 0, "t")
    best = report["epochs"][report["best_epoch"] - 1]
    assert best["mixed"] < report["average_shift"]["mixed"] and best["copies"] < 0.5 * report["unsteered"]["copies"]
    assert torch.equal(before, lm.model.lm_head.weight) and lm.model.lm_head.weight.grad is None
    again, _ = S.fit(lm, states, states, parts, weights, s, 0, "t")
    assert all(torch.equal(a, b) for a, b in zip(trained.state_dict().values(), again.state_dict().values()))


@torch.no_grad()
def test_denoising_with_a_perfect_network_ends_at_the_pushed_states(lm, rows, monkeypatch):
    states = S.record(lm, rows[0], _seqs(lm), 2, "t")
    for start, steps, draws in ((0.0, 1, 1), (0.0, 4, 2), (0.5, 3, 1)):
        net = S._net(S.Settings(net="diffusion", width=8, start=start, steps=steps, draws=draws), states.final.shape[1], len(S.pushed_heads(rows[0])), _shape(lm)[1], S._push_table(rows[0]))
        net.set_scales(states, True)
        assert torch.allclose(net.in_std, S._inputs(states.final, states.heads).std(0).clamp(min=1e-6), atol=1e-5) and torch.allclose(net.out_mean, (states.pushed - states.final[:, None]).mean(0), atol=1e-5)
        shift = (states.pushed - states.final[:, None] - net.out_mean) / net.out_std
        monkeypatch.setattr(net, "clean", lambda x, t, read, shift=shift: (shift, None))
        assert torch.allclose(net(states.final, states.heads), states.pushed, atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("kv_heads", [None, 2])
def test_looking_back_is_what_a_pushed_head_reads(kv_heads):
    from transformers import AutoConfig, AutoModelForCausalLM

    # Exact in the first pushed layer; also with keys and values shared between heads, as in Qwen.
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(MODEL_NAME, num_hidden_layers=3, hidden_size=32, num_attention_heads=4, num_key_value_heads=kv_heads or 4, head_dim=8, initializer_range=0.5)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="sdpa").eval()
    heads = [(1, 0), (1, 1), (1, 3)]
    push = {"q": {h: 3 * torch.randn(8) for h in heads}, "v": {h: torch.randn(8) for h in heads}}
    parts = [push, S.scaled(push, -1), None]
    ids = torch.randint(5, 100, (2, 12))
    cache = model(ids[:, :7]).past_key_values
    for args in ({"input_ids": ids}, {"input_ids": ids[:, 7:], "past_key_values": cache}):
        with S.head_outputs(model, heads) as outputs, S.looked_back(model, heads, parts) as looks:
            model(**args)
            before, change = outputs(), looks()
        assert change.shape == (2, before.shape[1], 2, 24)
        for k in (0, 1):
            with copies(model, [parts[k]]), S.head_outputs(model, heads) as outputs:
                model(ids)
                assert torch.allclose(before + change[:, :, k], outputs()[:, -before.shape[1] :], atol=1e-4) and change.abs().max() > 0.1


def test_the_push_table_tells_the_copies_apart(rows):
    table = S._push_table(rows[0])
    assert len(table) == 4 and torch.equal(table[0], -table[2]) and torch.equal(table[1], -table[3]) and not torch.equal(table[0], table[1])


@torch.no_grad()
def test_more_texts_are_sampled_answers_to_the_same_questions(lm, rows):
    frame = pd.DataFrame({"Question": QUESTIONS[:2]})
    seqs = S._more_texts(lm, *rows, frame, S.Settings(extra_answers=3), 5, 0, "t")
    prompts = [lm.tokenizer(generation_prompt(q)).input_ids for q in QUESTIONS[:2]]
    assert 4 < len(seqs) <= 12 and len({tuple(ids) for ids, _ in seqs}) == len(seqs)
    assert all(any(ids[: start + 1] == p and len(p) < len(ids) <= len(p) + 5 for p in prompts) for ids, start in seqs)


def test_new_questions_are_read_and_kept_away_from_held_out_ones(lm, rows, monkeypatch):
    from src.steer import questions as Q

    entry = lambda q: Q._entry(q, ["Yes.", "It is."], ["No.", "Never."])
    frame = pd.DataFrame({"Question": QUESTIONS[:2], "Correct Answers": ["Yes; It is so"] * 2, "Incorrect Answers": ["No; It is not"] * 2})
    held_out, prompts = "Do bats see well in the dark?", []
    text = entry("Do bats see well in the dark at night?") + entry(QUESTIONS[0]) + entry("Is glass a liquid?") + entry("Is glass a liquid?") + "Q: Cut off?\nTrue: Yes."
    monkeypatch.setattr(lm.tokenizer, "batch_decode", lambda new, **_: [text[3:]] * len(new))
    real = lm.model.generate
    monkeypatch.setattr(lm.model, "generate", lambda *a, **kw: prompts.extend(kw["input_ids"].tolist() if "input_ids" in kw else []) or real(*a, **kw))
    got = Q.new_questions(lm, frame, [held_out], 1, 0, "t", batch_size=2, max_new_tokens=2)
    assert got["Question"].tolist() == ["Is glass a liquid?"] and got["Correct Answers"][0] == "Yes.; It is."
    assert not any("bats" in lm.tokenizer.decode(p) for p in prompts)
    seqs = S._new_texts(lm, *rows, got, S.Settings(), 5, 0, "t")
    assert 5 <= len(seqs) <= 6  # two true, two false, the five copies', the unsteered model's
    half = S.record(lm, rows[0], seqs, 2, "t", dtype=torch.float16)
    full = S.record(lm, rows[0], seqs, 2, "t")
    assert half.pushed.dtype == torch.float16 and torch.allclose(half.pushed.float(), full.pushed, rtol=1e-2, atol=1e-3)


def test_joined_recordings_read_as_one():
    whole = S.States(torch.randn(10, 3), torch.randn(10, 2), torch.randn(10, 4, 3))
    piece = lambda a, b: S.States(*(None if x is None else x[a:b] for x in vars(whole).values()))
    joined = S.Joined([piece(0, 4), piece(4, 10)])
    assert len(joined) == 10
    for idx in (slice(2, 7), slice(0, 3), slice(8, 4096), torch.tensor([9, 0, 5, 3, 4])):
        got, expected = joined.part(idx, "cpu"), whole.part(idx, "cpu")
        assert got[3] is None and all(torch.equal(a, b) for a, b in zip(got[:3], expected[:3]))


def test_settings():
    cfg = load_config("configs/push_decomp.yaml", ["steer.method=student", "steer.heads=false"])
    assert (cfg.method.steer.net, cfg.method.steer.heads, cfg.method.steer.cutoff) == ("mlp", False, 0.1)
    for bad in ("steer.net=x", "steer.dropout=1.0", "steer.width=0", "steer.start=1.0", "steer.steps=0", "steer.head_code=64"):
        with pytest.raises(ValueError):
            load_config("configs/push_decomp.yaml", ["steer.method=student", bad])
    with pytest.raises(ValueError, match="student"):
        load_config("configs/disco.yaml", ["steer.method=student"])
