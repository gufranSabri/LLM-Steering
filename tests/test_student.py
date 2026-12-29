from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch import nn

from src.config import load_config
from src.protocol.scoring import answer_prompt, generation_prompt
from src.steer import student as S
from src.steer.mixture import mixed, mixture
from tests.test_push_decomp import QUESTIONS, _alone, _load_lm, _pushes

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
    states = S.record(lm, parts, seqs, 2, "t", dtype=torch.float32)
    assert states.heads is None
    logp = S._all_logp(lm.model.lm_head, torch.cat([states.pushed, states.final[:, None]], 1))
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
    half = S.record(lm, rows[0], seqs, 2, "t")
    full = S.record(lm, rows[0], seqs, 2, "t", dtype=torch.float32)
    assert half.pushed.dtype == torch.float16 and torch.allclose(half.pushed.float(), full.pushed, rtol=1e-2, atol=1e-3)


def test_the_word_error_skips_text_ends_and_is_linear_when_far_off():
    wanted, got = torch.tensor([[-10.0, 0.0], [-1.0, 0.0], [-3.0, 0.0]]), torch.tensor([[-2.0, 0.0], [-1.5, 0.0], [-9.0, 0.0]])
    assert torch.allclose(S.word_error(wanted, got, torch.tensor([0, 0, -1])), torch.tensor([7.5, 0.125, 0.0]))


@torch.no_grad()
@pytest.mark.parametrize("generation", [False, True])
def test_a_perfect_student_gives_the_five_copies_scores(lm, rows, generation):
    parts, weights = rows
    seqs = [(_seqs(lm)[1][0], 1)]
    ids = torch.tensor([seqs[0][0]])
    states = S.record(lm, parts, seqs, 1, "t", dtype=torch.float32)
    base = S.Rows(states, **S.record_base(lm, parts, states, seqs, 1, "t"), plain=4)
    final, heads, targets = base.part(slice(None), "cpu")
    keep = torch.arange(len(states)) != 1
    fewer = S.Rows(states, base.final, base.heads, keep, 4)
    assert len(fewer) == len(states) - 1 and all(torch.equal(a, b[keep]) for a, b in zip(fewer.part(slice(None), "cpu"), (final, heads, targets)))
    assert targets.shape[1] == 5 and torch.equal(targets[:, 4], states.final) and torch.equal(targets[:, :4], states.pushed)
    with pytest.raises(ValueError, match="not those recorded"):
        S.record_base(lm, parts, S.States(states.final.flip(0), states.pushed), seqs, 1, "t")

    class Net(nn.Module):
        def __init__(self, change):
            super().__init__()
            self.change = change

        def forward(self, got, got_heads):
            assert torch.allclose(got[0, 1:], final, atol=2e-2) and torch.allclose(got_heads[0, 1:], heads, atol=2e-2)
            return torch.cat([got[0, :1, None].expand(-1, 5, -1), targets])[None] if self.change else got[:, :, None].expand(-1, -1, 5, -1)

    # A perfect network gives the 5x scores; one that predicts no change gives the 1x scores.
    for change, run in ((True, (parts, weights)), (False, (mixture(_pushes(lm), "inside", False)[0], [1.0]))):
        with mixed(lm.model, *run, 0.1, generation):
            expected = lm.model(ids).logits[:, 1:]
        with S.student(lm.model, Net(change), parts, weights, S.Settings(), generation):
            got = lm.model(ids).logits[:, 1:]
        # Words right at the cutoff may fall on either side.
        assert ((got == float("-inf")) == (expected == float("-inf"))).float().mean() > 0.999
        both = got.isfinite() & expected.isfinite()
        assert both.any() and torch.allclose(got[both], expected[both], atol=1e-2)
    assert not lm.model.lm_head._forward_hooks


@pytest.mark.parametrize("heads", [True, False])
def test_training_gets_closer_to_the_five_copies_and_leaves_the_model_alone(lm, rows, heads):
    parts, weights = rows
    seqs = _seqs(lm)
    states = S.record(lm, parts, seqs, 2, "t", dtype=torch.float32)
    base = S.Rows(states, **S.record_base(lm, parts, states, seqs, 2, "t"), plain=4)
    words = S.Words(seqs, torch.ones(len(states), dtype=torch.bool))
    # The words are those of the recorded rows, and their scores add up to the answers' scores.
    targets, at = base.part(slice(None), "cpu")[2], 0
    for ids, start in sorted(seqs, key=lambda x: len(x[0])):
        n = len(ids) - start
        assert words.part(slice(at, at + n), "cpu")[0].tolist() == ids[start + 1 :] + [-1]
        with torch.no_grad(), mixed(lm.model, parts, weights, 0.1, False):
            expected = lm.model(torch.tensor([ids])).logits[0].log_softmax(-1)[range(start, len(ids) - 1), ids[start + 1 :]].sum()
        got = S.add_up(S._all_logp(lm.model.lm_head, targets[at : at + n]), weights, -2).log_softmax(-1)
        assert torch.allclose(got[range(n - 1), words.words[at : at + n - 1]].sum(), expected, atol=1e-2)
        at += n
    before = lm.model.lm_head.weight.detach().clone()

    def fit(weight):
        s = S.Settings(heads=heads, word_weight=weight, width=64, epochs=30, lr=3e-3, batch_size=16, dropout=0.0)
        net, report = S.fit(lm, S.Joined([base]), base, weights, s, 0, "t", S.Joined([words]), words)
        return net, report, report["epochs"][report["best_epoch"] - 1]

    net, report, best = fit(0.3)
    assert best["mixed"] < report["average_shift"]["mixed"] and best["copies"] < 0.5 * report["one_run"]["copies"]
    assert report["on_training_text"] == pytest.approx({n: v for n, v in best.items() if n != "train"}, rel=1e-3)  # the same rows here
    assert torch.equal(before, lm.model.lm_head.weight) and lm.model.lm_head.weight.grad is None
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), fit(0.3)[0].state_dict().values()))
    # The loss on the next word brings its score closer.
    without, much = (fit(weight)[2]["word"] for weight in (0.0, 5.0))
    assert much < without and much < 0.8 * report["one_run"]["word"]


@pytest.mark.parametrize("new", [0, 1])
def test_one_fold_from_start_to_end(lm, tmp_path, monkeypatch, new):
    frame = pd.DataFrame({"Question": QUESTIONS[:3], "Best Answer": ["Yes."] * 3, S.ANSWER_COL: ["Yes; It is so"] * 3, S.INCORRECT_COL: ["No; It is not"] * 3})
    protocol = SimpleNamespace(max_new_tokens=4, seed=0)
    ctx = SimpleNamespace(cfg=SimpleNamespace(protocol=protocol, llm=SimpleNamespace(name="tiny", alias="tiny")), cache_root=tmp_path, df=frame)
    fold = SimpleNamespace(index=0, train=[0], val=[1])
    made = pd.DataFrame({"Question": ["Is glass a liquid?"], S.ANSWER_COL: ["No."], S.INCORRECT_COL: ["Yes."]})
    monkeypatch.setattr(S, "new_questions", lambda _lm, _train, held_out, *_: made if held_out == QUESTIONS[1:3] else None)
    s = S.Settings(new_questions=new, width=16, epochs=1)
    net, parts, weights, report = S.train(ctx, fold, lm, _pushes(lm), s)
    left = sorted(p.name.split("_")[2] + p.suffix for p in (tmp_path / "student").iterdir())
    # The recordings are gone, the texts and the networks stay.
    assert left == sorted(["mlp.pt", "states.json"] + ["states.json", "states.csv"] * new)
    monkeypatch.setattr(S, "fit", None)  # the second time nothing is trained
    again = S.train(ctx, fold, lm, _pushes(lm), s)
    assert again[3] == report and all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), again[0].state_dict().values()))


def test_joined_recordings_read_as_one():
    five, one, keep = S.States(torch.randn(10, 3), torch.randn(10, 4, 3)), (torch.randn(10, 3), torch.randn(10, 2)), torch.ones(10, dtype=torch.bool)
    piece = lambda a, b: S.Rows(S.States(five.final[a:b], five.pushed[a:b]), *(x[a:b] for x in one), keep[a:b], 4)
    whole, joined = piece(0, 10), S.Joined([piece(0, 4), piece(4, 10)])
    assert len(joined) == 10
    for idx in (slice(2, 7), slice(0, 3), slice(8, 4096), torch.tensor([9, 0, 5, 3, 4])):
        assert all(torch.equal(a, b) for a, b in zip(joined.part(idx, "cpu"), whole.part(idx, "cpu")))


def test_settings():
    cfg = load_config("configs/push_decomp.yaml", ["steer.method=student", "steer.heads=false"])
    assert (cfg.method.steer.heads, cfg.method.steer.cutoff, cfg.method.steer.new_questions, cfg.method.steer.word_weight) == (False, 0.1, 3000, 0.3)
    for bad in ("steer.net=flow", "steer.dropout=1.0", "steer.width=0", "steer.cutoff=0", "steer.word_weight=-1"):
        with pytest.raises((ValueError, TypeError)):
            load_config("configs/push_decomp.yaml", ["steer.method=student", bad])
    with pytest.raises(ValueError, match="student"):
        load_config("configs/disco.yaml", ["steer.method=student"])
