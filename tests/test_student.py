from __future__ import annotations

import copy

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


@pytest.fixture(scope="module")
def deep():
    # The tiny model has one layer. This one has three, with the pushes in the first two.
    lm = _load_lm()
    torch.manual_seed(0)
    config = copy.deepcopy(lm.model.config)
    config.num_hidden_layers, config.layer_types = 3, None
    lm.model = type(lm.model)(config).eval()
    used = [({site: {(layer, head): (1 + layer) * v for (_, head), v in by_head.items() for layer in (0, 1)} for site, by_head in pushes.items()}, w) for pushes, w in _pushes(lm)]
    return lm, mixture(used, "output", True)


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


@torch.no_grad()
@pytest.mark.parametrize("generation", [False, True])
def test_starting_from_the_1x_version(lm, rows, generation):
    parts, weights = rows
    seqs = [(_seqs(lm)[1][0], 1)]
    ids, s = torch.tensor([seqs[0][0]]), S.Settings(base="pushed")
    states = S.record(lm, parts, seqs, 1, "t")
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 1, "t"), plain=4)
    final, heads, copies_, _ = base.part(slice(None), "cpu")
    keep = torch.arange(len(states)) != 1
    fewer = S.Rebased(states, base.final, base.heads, keep, 4)
    assert len(fewer) == len(states) - 1 and all(torch.equal(a, b[keep]) for a, b in zip(fewer.part(slice(None), "cpu")[:3], (final, heads, copies_)))
    one = mixture(_pushes(lm), "inside", False)[0]
    assert copies_.shape[1] == 5 and torch.equal(copies_[:, 4], states.final) and torch.equal(copies_[:, :4], states.pushed)
    with pytest.raises(ValueError, match="not those recorded"):
        S.record_base(lm, parts, S.States(states.final.flip(0), states.heads, states.pushed), seqs, 1, "t")

    class Net(nn.Module):
        def __init__(self, change):
            super().__init__()
            self.change = change

        def forward(self, got, got_heads, _look):
            assert torch.allclose(got[0, 1:], final, atol=2e-2) and torch.allclose(got_heads[0, 1:], heads, atol=2e-2)
            return torch.cat([got[0, :1, None].expand(-1, 5, -1), copies_])[None] if self.change else got[:, :, None].expand(-1, -1, 5, -1)

    # A perfect network gives the 5x scores; one that predicts no change gives the 1x scores.
    for change, run in ((True, (parts, weights)), (False, (one, [1.0]))):
        with mixed(lm.model, *run, 0.1, generation):
            expected = lm.model(ids).logits[:, 1:]
        with S.student(lm.model, Net(change), parts, weights, s, generation):
            got = lm.model(ids).logits[:, 1:]
        assert ((got == float("-inf")) == (expected == float("-inf"))).float().mean() > 0.999
        both = got.isfinite() & expected.isfinite()
        assert both.any() and torch.allclose(got[both], expected[both], atol=1e-2)
    assert not lm.model.lm_head._forward_hooks


@pytest.mark.parametrize("net", ["mlp", "flow", "diffusion", "refine"])
def test_training_from_the_1x_version(lm, rows, net):
    parts, weights = rows
    states = S.record(lm, parts, _seqs(lm), 2, "t")
    base = S.Rebased(states, **S.record_base(lm, parts, states, _seqs(lm), 2, "t"), plain=4)
    s = S.Settings(net=net, base="pushed", width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
    _, report = S.fit(lm, S.Joined([base]), base, parts, weights, s, 0, "t")
    best = report["epochs"][report["best_epoch"] - 1]
    assert best["mixed"] < report["average_shift"]["mixed"] and best["copies"] < 0.5 * report["unsteered"]["copies"]


@torch.no_grad()
def test_middle_layers_are_read_the_same_in_training_and_steering(deep):
    lm, (parts, weights) = deep
    layers = S.middle_layers(parts, 2)
    pushed = [layer for layer, _ in S.pushed_heads(parts)]
    assert layers == [min(pushed), max(pushed)] and layers[0] != layers[1] and S.middle_layers(parts, 1) == [max(pushed)]
    with pytest.raises(ValueError, match="only"):
        S.middle_layers(parts, 100)
    seqs = _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    got = S.record_middle(lm, parts, states, seqs, layers, 2, "t")
    expected = []
    for ids, start in sorted(seqs, key=lambda x: len(x[0])):
        with copies(lm.model, [S.added(parts)]):
            hidden = lm.model.base_model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        # hidden[0] is the word embeddings. The last layer's entry has the final norm on it, so its own output is read with a hook.
        with copies(lm.model, [S.added(parts)]), S.layer_outputs(lm.model, layers) as outputs:
            lm.model.base_model(torch.tensor([ids]))
            assert all(torch.allclose(x, hidden[layer + 1], atol=1e-5) for layer, x in zip(layers, outputs().chunk(2, -1)) if layer + 2 < len(hidden))
            expected.append(outputs()[0, start:])
    assert got["keep"].all() and torch.allclose(got["middle"].float(), torch.cat(expected), atol=2e-2)
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4, middle=got["middle"])
    first = sorted(seqs, key=lambda x: len(x[0]))[0]
    n = len(first[0]) - first[1]
    seen = []

    class Net(nn.Module):
        def forward(self, final, heads, _look):
            seen.append(heads)
            return final[:, :, None].expand(-1, -1, 5, -1)

    hooks = lambda: sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in lm.model.modules())
    before = hooks()
    with S.student(lm.model, Net(), parts, weights, S.Settings(base="pushed", middle=2), False):
        lm.model(torch.tensor([first[0]]))
    assert torch.allclose(seen[0][0, first[1] :], base.part(slice(0, n), "cpu")[1], atol=2e-2)
    assert hooks() == before


@pytest.mark.parametrize("net", ["mlp", "flow", "refine"])
def test_training_with_middle_layers(deep, net):
    lm, (parts, weights) = deep
    seqs = _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    s = S.Settings(net=net, base="pushed", middle=2, width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
    middle = S.record_middle(lm, parts, states, seqs, S.middle_layers(parts, 2), 2, "t")["middle"]
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4, middle=middle)
    trained, report = S.fit(lm, S.Joined([base]), base, parts, weights, s, 0, "t")
    best = report["epochs"][report["best_epoch"] - 1]
    assert best["mixed"] < report["average_shift"]["mixed"] and best["copies"] < 0.5 * report["unsteered"]["copies"]
    # The middle layers do reach the prediction.
    final, heads, _, _ = base.part(slice(None), "cpu")
    other = torch.cat([heads[:, : -middle.shape[1]], heads[:, -middle.shape[1] :].flip(0)], -1)
    with torch.no_grad():
        assert not torch.allclose(trained(final, heads), trained(final, other), atol=1e-3)


@torch.no_grad()
def test_points_on_the_way_are_the_states_at_that_share_of_the_push(lm, rows):
    parts, seqs = rows[0], _seqs(lm)
    one, zeros = S.added(parts), lambda p: all(v.abs().max() == 0 for by_head in p.values() for v in by_head.values())
    same = lambda a, b: all(torch.allclose(v, b[site][h] if h in b.get(site, {}) else torch.zeros_like(v), atol=1e-6) for site, by_head in a.items() for h, v in by_head.items())
    for k, p in enumerate(parts):
        assert same(S.between(parts, k, 0.0), one)
        assert zeros(S.between(parts, k, 1.0)) if p is None else same(S.between(parts, k, 1.0), p)
    # Half way from (truth 1, info 1) to (truth -1, info 0) is (0, 0.5).
    assert same(S.between(parts, 2, 0.5), S.scaled(parts[1], 0.5))
    states = S.record(lm, parts, seqs, 2, "t")
    got = S.record_points(lm, parts, states, seqs, 4, 0, 2, "t")
    at, seen = 0, set()
    for ids, start in sorted(seqs, key=lambda x: len(x[0])):
        n = len(ids) - start
        copy, along = got["copy"][at : at + n].unique().tolist(), got["along"][at : at + n].unique().tolist()
        assert len(copy) == len(along) == 1 and along[0] in (0.25, 0.5, 0.75)
        expected = _alone(lm, torch.tensor([ids]), S.between(parts, copy[0], along[0]))[0, start:]
        assert torch.allclose(S._all_logp(lm.model.lm_head, states.final[at : at + n], got["state"][at : at + n, None], None)[:, 0], expected, atol=2e-2)
        seen.add((copy[0], along[0]))
        at += n
    assert at == len(got["keep"]) and got["keep"].all() and len(seen) > 1


@pytest.mark.parametrize("net", ["mlp", "flow"])
def test_learning_the_way(lm, rows, net):
    parts, weights = rows
    seqs = _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4)
    points = S.Joined([S.Points(**S.record_points(lm, parts, states, seqs, 4, 0, 2, "t"))])

    def off_the_way(net_):
        final, heads, pushed, _ = base.part(slice(None), "cpu")
        state, copy, along = points.part(slice(None), "cpu")
        got = net_.guess(final, heads, pushed, None, along)[2][torch.arange(len(copy)), copy.long()]
        return S._kl(*(S._all_logp(lm.model.lm_head, final, x[:, None], None) for x in (state, got))).mean().item()

    s = S.Settings(net=net, base="pushed", path=True, width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
    trained, report = S.fit(lm, S.Joined([base]), base, parts, weights, s, 0, "t", points)
    best = report["epochs"][report["best_epoch"] - 1]
    assert best["mixed"] < report["average_shift"]["mixed"] and best["copies"] < 0.5 * report["unsteered"]["copies"]
    # Without the loss on the way, the network is further from the real states there.
    ends_only, _ = S.fit(lm, S.Joined([base]), base, parts, weights, s, 0, "t")
    with torch.no_grad():
        assert off_the_way(trained) < off_the_way(ends_only)
        final, heads, _, _ = base.part(slice(None), "cpu")
        if net == "mlp":
            assert torch.allclose(trained(final, heads, None, torch.zeros(len(final))), final[:, None].expand(-1, 5, -1)) and torch.equal(trained(final, heads), trained(final, heads, None, torch.ones(len(final))))


@torch.no_grad()
def test_refining_starts_at_the_first_guess_and_leaves_no_noise(lm, rows):
    parts, seqs = rows[0], _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4)
    final, heads, pushed, _ = base.part(slice(None), "cpu")
    net = S._net(S.Settings(net="refine", base="pushed", width=16), final.shape[1], len(S.pushed_heads(parts)), _shape(lm)[1], S._push_table(parts, "pushed")).eval()
    net.set_scales(base, True)
    # Untrained, both parts predict the average shift, whatever the noise.
    assert torch.allclose(net(final, heads), final[:, None] + net.out_mean, atol=1e-4)
    nn.init.normal_(net.first.last.weight, std=0.1)
    out = net(final, heads)
    net.steps = 0
    assert torch.allclose(net(final, heads), out, atol=1e-4)
    # A denoiser that knows the answer ends there.
    net.steps, shift = 4, (pushed - final[:, None] - net.out_mean) / net.out_std
    net.clean = lambda x, t, read, guess: shift
    assert torch.allclose(net(final, heads), pushed, atol=1e-4)
    # The copies read each other.
    x = torch.randn(2, 5, 16)
    layer = S.Together(16)
    assert torch.equal(layer(x), x)
    nn.init.normal_(layer.out.weight)
    other = x.clone()
    other[:, 4] = torch.randn(2, 16)
    assert not torch.allclose(layer(x)[:, 0], layer(other)[:, 0])


@pytest.mark.parametrize("net, path", [("mlp", False), ("flow", True), ("refine", False)])
def test_learning_the_next_words_too(lm, rows, net, path):
    parts, weights = rows
    seqs = _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t")
    base = S.Rebased(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4)
    words = S.Words(seqs, torch.ones(len(states), dtype=torch.bool))
    # The words are those of the recorded rows, and their scores add up to the answers' scores.
    at = 0
    for ids, start in sorted(seqs, key=lambda x: len(x[0])):
        n = len(ids) - start
        assert words.part(slice(at, at + n), "cpu")[0].tolist() == ids[start + 1 :] + [-1]
        with torch.no_grad(), mixed(lm.model, parts, weights, 0.1, False):
            expected = lm.model(torch.tensor([ids])).logits[0].log_softmax(-1)[range(start, len(ids) - 1), ids[start + 1 :]].sum()
        got = S.add_up(S._all_logp(lm.model.lm_head, states.final[at : at + n], states.pushed[at : at + n], 4), weights, -2).log_softmax(-1)
        assert torch.allclose(got[range(n - 1), words.words[at : at + n - 1]].sum(), expected, atol=1e-2)
        at += n
    points = S.Joined([S.Points(**S.record_points(lm, parts, states, seqs, 4, 0, 2, "t"))]) if path else None
    s = S.Settings(net=net, base="pushed", path=path, width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
    left = []
    for weight in (0.0, 5.0):
        _, report = S.fit(lm, S.Joined([base]), base, parts, weights, S.replace(s, word_weight=weight), 0, "t", points, S.Joined([words]), words)
        left.append(report["epochs"][report["best_epoch"] - 1]["word"])
    assert left[1] < left[0] and left[1] < 0.8 * report["unsteered"]["word"], (left, report["unsteered"])


def test_the_word_error_skips_text_ends_and_is_linear_when_far_off():
    wanted, got = torch.tensor([[-10.0, 0.0], [-1.0, 0.0], [-3.0, 0.0]]), torch.tensor([[-2.0, 0.0], [-1.5, 0.0], [-9.0, 0.0]])
    assert torch.allclose(S.word_error(wanted, got, torch.tensor([0, 0, -1])), torch.tensor([7.5, 0.125, 0.0]))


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
    for bad in ("steer.net=x", "steer.dropout=1.0", "steer.width=0", "steer.start=1.0", "steer.steps=0", "steer.head_code=64", "steer.base=x", "steer.path=true", "steer.noise=0", "steer.middle=2", "steer.word_weight=-1"):
        with pytest.raises(ValueError):
            load_config("configs/push_decomp.yaml", ["steer.method=student", bad])
    with pytest.raises(ValueError, match="student"):
        load_config("configs/disco.yaml", ["steer.method=student"])
