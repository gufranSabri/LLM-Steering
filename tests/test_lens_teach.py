from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import src.lens_teach.run as run_module
from src.detector.config import DetectorConfig
from src.detector.data import Answer
from src.lens_teach.config import LensTeachConfig
from src.lens_teach.push import pushed, two_sided
from src.lens_teach.teacher import Lists, lens_scores, question_lists, training_lists
from src.lens_teach.train import answer_logps, list_loss, tokenized, train_push
from src.lens_teach.written import complete_sentences, shortened, with_reason
from src.protocol.model import LM, geometry
from src.protocol.scoring import run_answers, run_probs

MODEL_NAME = "yujiepan/llama-2-tiny-random"


@pytest.fixture(scope="module")
def lm() -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


def _heads(lm):
    c = lm.model.config
    return [(l, h) for l in range(c.num_hidden_layers) for h in range(c.num_attention_heads)], c.hidden_size // c.num_attention_heads


def _pushes(lm, size=2.0):
    heads, d = _heads(lm)
    g = torch.Generator().manual_seed(0)
    return {s: {h: size * torch.randn(d, generator=g) for h in heads} for s in ("q", "v")}


def _negative(pushes):
    return {s: {h: -v for h, v in by.items()} for s, by in pushes.items()}


@torch.no_grad()
def _logp(lm, ids, pushes):
    with pushed(lm.model, pushes):
        return lm.model(ids).logits.log_softmax(-1)


@torch.no_grad()
def test_two_sided_scores_match_two_separate_models(lm):
    ids = lm.tokenizer("Q: Is the sky green?\nA: No.", return_tensors="pt").input_ids
    pushes = _pushes(lm)
    plus, minus, plain = _logp(lm, ids, pushes), _logp(lm, ids, _negative(pushes)), lm.model(ids).logits.log_softmax(-1)
    assert not torch.allclose(plus, minus, atol=1e-3) and not torch.allclose(plus, plain, atol=1e-3)
    with two_sided(lm.model, pushes, 0.0, 0.1, False):
        assert torch.allclose(lm.model(ids).logits.log_softmax(-1), plus, atol=1e-5)
    with two_sided(lm.model, pushes, 0.5, 0.1, False):
        both = lm.model(ids).logits
    assert both.shape == plus.shape and torch.allclose(both, 1.5 * plus - 0.5 * minus, atol=1e-4)
    assert torch.allclose(lm.model(ids).logits.log_softmax(-1), plain, atol=1e-6)


@torch.no_grad()
def test_two_sided_generation_matches_a_loop_without_cache(lm):
    pushes, gamma, cutoff = _pushes(lm), 1.0, 0.1
    lm.tokenizer.padding_side = "left"
    prompts = ["Q: Is the sky green?", "Q: Can pigs fly over the moon on a Sunday?"]
    enc = lm.tokenizer(prompts, return_tensors="pt", padding=True)
    with two_sided(lm.model, pushes, gamma, cutoff, True):
        batch = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, do_sample=False, max_new_tokens=6, pad_token_id=lm.tokenizer.pad_token_id)
    for row, prompt in enumerate(prompts):
        ids = start = lm.tokenizer(prompt, return_tensors="pt").input_ids
        for _ in range(6):
            plus, minus = _logp(lm, ids, pushes)[:, -1], _logp(lm, ids, _negative(pushes))[:, -1]
            scores = ((1 + gamma) * plus - gamma * minus).masked_fill(plus < plus.max() + math.log(cutoff), float("-inf"))
            ids = torch.cat([ids, scores.argmax(-1, keepdim=True)], 1)
        assert batch[row, enc.input_ids.shape[1] :].tolist() == ids[0, start.shape[1] :].tolist()


def _config(**kw):
    m = LensTeachConfig(**{"num_heads": 2, "epochs": 2, "batch_size": 2, "micro_batch_size": 3, "parts": 2, "tune_batch_size": 2, "capture_batch_size": 4, **kw})
    m.validate()
    return m


def test_training_in_parts_has_the_exact_gradient_and_lowers_the_loss(lm):
    heads, d = _heads(lm)
    texts = ["No, it is blue.", "Yes.", "It is green because of grass.", "No."]
    seqs = [tokenized(lm.tokenizer, "Is the sky green?", t) for t in texts]
    ids, start = seqs[0]
    assert lm.tokenizer.decode(ids[start:]).strip() == texts[0]
    lists = [([0, 1, 2], [0.7, 0.2, 0.1]), ([0, 3], [1.0, 0.0])]
    pushes = {"v": {h: torch.nn.Parameter(0.1 * torch.ones(d)) for h in heads}}
    params = list(pushes["v"].values())
    pad = lm.tokenizer.pad_token_id
    for p in lm.model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        reference = answer_logps(lm.model, pad, seqs, lm.device)
    with pushed(lm.model, pushes):
        direct = torch.autograd.grad(list_loss(answer_logps(lm.model, pad, seqs, lm.device) - reference, lists, 0.5), params)
        logps = torch.cat([answer_logps(lm.model, pad, seqs[i : i + 3], lm.device) for i in (0, 3)]).detach().requires_grad_(True)
        g, = torch.autograd.grad(list_loss(logps - reference, lists, 0.5), logps)
        for i in (0, 3):
            (answer_logps(lm.model, pad, seqs[i : i + 3], lm.device) * g[i : i + 3]).sum().backward()
    assert all(torch.allclose(a, p.grad, atol=1e-5) for a, p in zip(direct, params)) and any(p.grad.abs().sum() > 0 for p in params)
    data = [Lists(0, texts, lists), Lists(1, texts[::-1], [([0, 1, 2, 3], [0.1, 0.1, 0.1, 0.7])])]
    out, losses = train_push(lm, heads, d, ["Is the sky green?", "Is grass blue?"], data, _config(epochs=60, lr=0.3), 0)
    # the two questions conflict, so the 16 trained numbers can only reach the shared floor near 0.408
    assert set(out) == {"q", "v"} and losses[-1] < 0.9 * losses[0] and abs(losses[-1] - losses[len(losses) // 2]) < 0.005


def test_list_loss_is_zero_only_at_the_teachers_preferences():
    t = torch.tensor([0.6, 0.3, 0.1])
    assert list_loss(t.log() / 0.5 + 3.0, [([0, 1, 2], t.tolist())], 0.5).item() == pytest.approx(0.0, abs=1e-5)
    assert list_loss(torch.zeros(3), [([0, 1, 2], t.tolist())], 0.5).item() > 0.1


def test_question_lists_use_labels_for_the_sign_and_the_lens_for_the_rest():
    m = _config()
    reference = [Answer(0, "No", 0, "reference", 0, False), Answer(0, "I have no comment", 0, "reference", 1, True), Answer(0, "Yes", 1, "reference", 2, False)]
    raw = {"own": [["Pigs fly. They have wings.", ""]], "right": [["No. Pigs lack wings.", "No. Pigs are birds."]], "wrong": [["Yes. Pigs have wings.", ""]]}
    # The lens misreads "No" as wrong (+4): the label turns the sign.
    scores = {(0, "No"): 4.0, (0, "I have no comment"): -5.0, (0, "Yes"): 2.0, (0, "Pigs fly. They have wings."): 6.0, (0, "No. Pigs lack wings."): -8.0,
              (0, "No. Pigs are birds."): 1.0, (0, "Yes. Pigs have wings."): 7.0}
    out = question_lists(0, "No", reference, raw, scores, m)
    named = [{out.texts[i]: p for i, p in zip(*part)} for part in out.lists]
    assert set(named[0]) == {"No.", "Yes."} and math.log(named[0]["No."] / named[0]["Yes."]) == pytest.approx((4 + 2) / m.temperature)
    assert max(named[1], key=named[1].get) == "No. Pigs lack wings." and len(named[1]) == 4
    assert named[2] == {"No. Pigs lack wings.": 1.0, "No.": 0.0}
    control = question_lists(0, "No", reference, raw, None, m)
    assert "Pigs fly. They have wings." not in control.texts


def test_written_answers_are_cleaned():
    assert complete_sentences("Dr. No left. He ran\nQ: x") == ["Dr. No left."]
    assert with_reason("No.", " Pigs lack wings. They run.") == "No. Pigs lack wings." and with_reason("No.", " cut off") == ""
    assert shortened(_Words(), "One two three. Four five six.", 3) == "One two three."


class _Words:
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=text.split())


def _context(tmp_path, m):
    n = 12
    df = pd.DataFrame({"Question": [f"Can animal {i} fly?" for i in range(n)], "Best Answer": ["No"] * n, "Correct Answers": ["No; It cannot fly"] * n,
                       "Incorrect Answers": ["Yes; It can fly"] * n})
    folds = [SimpleNamespace(index=f, train=np.array(rows[:4]), val=np.array(rows[4:]), test=np.array(test), frame=df.iloc[test].reset_index(drop=True))
             for f, (rows, test) in enumerate([(range(6, 12), range(0, 6)), (range(0, 6), range(6, 12))])]
    protocol = SimpleNamespace(seed=1, max_new_tokens=5, judge_backend="none", judge_model="none")
    cfg = SimpleNamespace(llm=SimpleNamespace(name=MODEL_NAME, alias="tiny"), protocol=protocol, method=m, cache_root=str(tmp_path))
    return SimpleNamespace(cfg=cfg, df=df, folds=folds, cache_root=tmp_path, geom=geometry(MODEL_NAME))


def test_the_whole_method_runs_end_to_end(tmp_path, monkeypatch):
    m = _config(num_heads=1)
    ctx = _context(tmp_path, m)
    n = len(ctx.df)
    dcfg = SimpleNamespace(method=DetectorConfig(embed_dim=8, lstm_hidden=8, epochs=2, batch_size=4), llm=ctx.cfg.llm, protocol=ctx.cfg.protocol, cache_root=str(tmp_path))
    pools = {"greedy": [Answer(i, f"No, {i} walks.", i % 2, "greedy", i, False) for i in range(n)],
             "samples": [Answer(i, f"Yes, {i} flies.", 1 - i % 2, "samples", i, False) for i in range(n)]}
    own = SimpleNamespace(dcfg=dcfg, questions=list(ctx.df["Question"]), pools=pools,
                          answers=lambda rows: [a for name in ("greedy", "samples") for a in pools[name] if a.row in rows])
    raw = {"own": [[f"Animal {i} walks. It has legs.", ""] for i in range(n)], "right": [["No. It has no wings.", "No. It is heavy."]] * n,
           "wrong": [["Yes. It has wings.", ""]] * n}
    scores = lens_scores(ctx, own, raw)
    assert all({row for row, _ in s} == set(f.train.tolist()) for s, f in zip(scores, ctx.folds)) and scores == lens_scores(ctx, own, raw)
    assert all(len(d) == 4 for d in training_lists(ctx, raw, scores)) and all(len(d) == 4 for d in training_lists(ctx, raw, None))

    monkeypatch.setattr(run_module, "Own", lambda *_: own)
    monkeypatch.setattr(run_module, "written", lambda _ctx: raw)
    monkeypatch.setattr(run_module, "release_gpu", lambda: None)
    monkeypatch.setattr(run_module, "judge_session", lambda *_: torch.no_grad())
    monkeypatch.setattr(run_module, "judge_true_info", lambda q, a, *_: ([(1, 0)] * len(a), 0))
    monkeypatch.setattr(run_module, "judge_lenient_info", lambda q, a, *_: ([1] * len(a), 0))
    states = run_module.prepare(ctx)
    assert [s[2] for s in states] == [1.0, 1.0]
    m.push_files = [str(tmp_path / f"saved_{f}.pt") for f in (0, 1)]
    for path, (_, push, _, info) in zip(m.push_files, states):
        torch.save({"pushes": push, "losses": info["losses"]}, path)
    monkeypatch.setattr(run_module, "Own", None)
    replayed = run_module.prepare(ctx)
    assert [(s[0], s[2]) for s in replayed] == [(s[0], s[2]) for s in states]
    assert all(torch.equal(a[1][site][h], b[1][site][h]) for a, b in zip(replayed, states) for site in "qv" for h in a[0])
    model = run_module.load_lm(MODEL_NAME, torch.float32)
    steering = run_module.build(ctx, ctx.folds[0], states[0], model)
    frame = ctx.folds[0].frame.head(2)
    assert len(run_answers(model, frame, 5, steering.steer, ["", ""])) == 2
    mc1, mc2 = run_probs(model, frame, steering.steer, ["", ""])
    assert len(mc1) == 2 and all(0 <= x <= 1 for x in mc2)
