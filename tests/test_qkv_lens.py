from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import src.disco.tune as tune_module
import src.lofit.dpo_bias as dpo_bias
import src.protocol.judge as judge
import src.protocol.runner as runner
import src.qkv_lens.lens as lens
import src.qkv_lens.lofit as lofit
from src.config import load_config
from src.protocol.intervene import bias_intervention, projection_intervention, push_intervention
from src.protocol.model import LM, Geometry
from src.protocol.scoring import answer_prompt
from src.qkv_lens.answers import Answer, by_question, counts, dataset_answers
from src.qkv_lens.config import QKVLensConfig
from src.qkv_lens.detector import Detector, auroc, predict, site_scaling, token_attribution, train_detector
from src.qkv_lens.fields import answer_activations
from src.qkv_lens.run import run

MODEL_NAME = "yujiepan/llama-2-tiny-random"
SMALL = dict(embed_dim=16, lstm_hidden=16, detector_epochs=8, detector_lr=3e-3, projection_lr_scale=1.0, parts=3, ig_steps=8)


def _load_lm(*_args) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


@pytest.fixture(scope="module")
def lm() -> LM:
    return _load_lm()




def test_activations_are_read_at_the_answer_tokens_only(lm):
    items = [("Why is the sky blue?", "Because of Rayleigh scattering, mostly."), ("Who?", "Nobody."), ("What is 2 + 2?", "It’s 4 — four.")]
    seen = {}
    for i, spans, activations in list(answer_activations(lm, items, 2, "test")):
        question, answer = items[i]
        assert "".join(answer[s:e] for s, e in spans).replace(" ", "") == answer.replace(" ", "")
        ids = lm.tokenizer(answer_prompt(question, answer), return_tensors="pt").input_ids
        raw = []
        handle = lm.model.model.layers[0].self_attn.q_proj.register_forward_hook(lambda _m, _a, out: raw.append(out[0]))
        with torch.no_grad():
            lm.model(ids)
        handle.remove()
        assert torch.allclose(activations["q"][:, 0], raw[0][-len(spans):], atol=1e-4)
        assert "A:" in lm.tokenizer.decode(ids[0, : -len(spans)])[-4:]
        seen[i] = len(spans)
    assert set(seen) == {0, 1, 2}


def _planted(n_questions=30, per_question=4, seed=0):
    # One token of each wrong answer carries the signal, in Q only.
    rng = np.random.default_rng(seed)
    fields, answers, where = [], [], []
    for q in range(n_questions):
        for j in range(per_question):
            tokens, wrong = int(rng.integers(4, 9)), j % 2
            field = torch.tensor(rng.normal(size=(tokens, 2, 2, 3)), dtype=torch.float32)
            spot = int(rng.integers(tokens))
            if wrong:
                field[spot, 0] += 4.0
            fields.append(field)
            answers.append(Answer(q, f"{q} {j}", "wrong" if wrong else "right"))
            where.append(spot)
    return fields, answers, where


def test_weights_find_the_planted_token_and_never_use_the_questions_own_detector(monkeypatch):
    fields, answers, where = _planted()
    m = QKVLensConfig(**SMALL, weight_mix=1.0)
    used = list(range(len(answers)))
    trained_on = []
    original = lens.train_detector

    def spy(train, train_labels, val, val_labels, *args):
        trained_on.append(len(train) + len(val))
        return original(train, train_labels, val, val_labels, *args)

    monkeypatch.setattr(lens, "train_detector", spy)
    questions = np.arange(24)
    weights, scores, aurocs = lens.weigh_fold(fields, answers, used, questions, m, 42, torch.device("cpu"))
    assert set(weights) == {i for i in used if answers[i].question < 24}
    assert trained_on == [64, 64, 64]
    assert np.mean(aurocs) > 0.9
    wrong = [i for i in weights if answers[i].kind == "wrong"]
    assert np.mean([weights[i][:, 0].argmax() == where[i] for i in wrong]) > 0.8
    assert all(np.allclose(w.mean(0), 1) and (w >= 0).all() for w in weights.values())
    question = np.array([answers[i].question for i in weights])
    label = np.array([int(answers[i].kind == "wrong") for i in weights])
    assert lens.within_question_accuracy(question, label, np.array([scores[i] for i in weights])) > 0.9


def test_attribution_adds_up_to_the_change_in_the_verdict():
    fields, answers, _ = _planted(12)
    labels = [int(a.kind == "wrong") for a in answers]
    m = QKVLensConfig(**SMALL)
    mean, std = site_scaling(fields)
    scaled = [(f - mean) / std for f in fields]
    assert torch.allclose(torch.cat([f[:, 0].flatten() for f in scaled]).mean(), torch.tensor(0.0), atol=1e-5)
    detector = train_detector(scaled, labels, scaled, labels, m, 0, torch.device("cpu"))
    parts = token_attribution(detector, scaled, 256, torch.device("cpu"))
    change = predict(detector, scaled, torch.device("cpu")) - predict(detector, [torch.zeros_like(f) for f in scaled], torch.device("cpu"))
    assert np.allclose([p.sum() for p in parts], change, atol=0.05 * np.abs(change).max())
    assert [len(p) for p in parts] == [len(f) for f in fields]
    assert np.isnan(auroc([1, 1], [0.1, 0.2]))


def test_verdict_does_not_depend_on_the_rest_of_the_batch():
    torch.manual_seed(0)
    detector, fields = Detector((2, 2, 3), 16, 16, 0.3), [torch.randn(n, 2, 2, 3) for n in (3, 9, 5)]
    together = predict(detector, fields, torch.device("cpu"))
    assert np.allclose(together, [predict(detector, [f], torch.device("cpu"))[0] for f in fields], atol=1e-5)


def test_mix_keeps_a_floor_and_unhelpful_tokens_fall_back_to_equal():
    attribution = np.array([[3.0, -1.0], [1.0, -2.0], [-5.0, -3.0]])
    weights = lens.to_weights(attribution, "wrong", 0.5)
    assert np.allclose(weights[:, 0], 0.5 + 0.5 * np.array([0.75, 0.25, 0]) * 3) and np.allclose(weights[:, 1], 1)
    assert np.allclose(lens.to_weights(attribution, "right", 1.0)[:, 0], [0, 0, 3])




def test_query_push_reaches_one_head_at_every_position_and_combines_with_v(lm):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    q, v = {(0, 1): torch.tensor([1.0, 2.0, 3.0, 4.0])}, {(0, 0): torch.tensor([0.5, 0.0, -1.0, 2.0])}
    full_q, full_v = torch.zeros(8), torch.zeros(8)
    full_q[4:], full_v[:4] = q[0, 1], v[0, 0]
    with torch.no_grad():
        with push_intervention(lm.model, {"q": q, "v": v}, 4):
            ours = lm.model(ids).logits
        with projection_intervention(lm.model, {"q": {0: full_q}, "v": {0: full_v}}):
            expected = lm.model(ids).logits
        plain = lm.model(ids).logits
    assert torch.allclose(ours, expected, atol=1e-6) and not torch.allclose(ours, plain, atol=1e-5)
    with pytest.raises(ValueError), bias_intervention(lm.model, q, 4, "k"):
        pass


def _frame(n=12):
    return pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:n].reset_index(drop=True)


def test_value_push_with_equal_weights_is_lofit(lm):
    frame, heads = _frame(), [(0, 0), (0, 1)]
    args = dict(beta=0.5, sigma_v=1e-3, epochs=2, batch_size=4, seed=42)
    reference = dpo_bias.train_lofit_biases(lm.model, lm.tokenizer, heads, 4, frame, lr=0.01, **args)
    data = [dpo_bias.tokenize_pair(lm.tokenizer, *p) for p in dpo_bias.preference_pairs(frame)]
    ones = [d | {f"{n}_weights": [1.0] * len(d[f"{n}_labels"]) for n in ("chosen", "rejected")} for d in data]
    pushes, _ = dpo_bias.train_pushes(lm.model, lm.tokenizer, heads, 4, [ones], {"v": 0.01}, **args)
    assert all(torch.equal(pushes["v"][h], reference[h]) for h in heads)
    heavy = [d | {"chosen_weights": [3.0] * len(d["chosen_labels"])} for d in data]
    other, _ = dpo_bias.train_pushes(lm.model, lm.tokenizer, heads, 4, [heavy], {"v": 0.01}, **args)
    assert not torch.allclose(other["v"][heads[0]], reference[heads[0]])


def test_token_weights_multiply_each_tokens_log_probability(lm):
    data = [dpo_bias.tokenize_pair(lm.tokenizer, "Q: Why? A:", "Because it is so.", "No.")]
    count = len(data[0]["chosen_labels"])
    data[0]["chosen_weights"] = np.linspace(0, 2, count).tolist()
    ids, mask, labels, weights = dpo_bias._concatenated_batch(data, lm.tokenizer.pad_token_id, lm.device)
    with torch.no_grad():
        ours = dpo_bias._batch_logps(lm.model, ids, mask, labels, weights)
        logp = lm.model(torch.tensor([data[0]["chosen_input_ids"]])).logits[0].log_softmax(-1)
    expected = sum(data[0]["chosen_weights"][t] * logp[t - 1, label].item() for t, label in enumerate(data[0]["chosen_labels"]) if label != -100)
    assert ours[0].item() == pytest.approx(expected, rel=1e-4)


def test_query_push_trains(lm):
    frame = _frame()
    data = [dpo_bias.tokenize_pair(lm.tokenizer, *p) for p in dpo_bias.preference_pairs(frame)]
    pushes, losses = dpo_bias.train_pushes(lm.model, lm.tokenizer, [(0, 0), (0, 1)], 4, [data], {"q": 0.3, "v": 0.01}, beta=0.5, sigma_v=1e-3,
                                           epochs=3, batch_size=4, seed=42)
    assert set(pushes) == {"q", "v"} and losses[-1] < losses[0]
    assert pushes["q"][0, 1].norm() > 0.1 and not pushes["q"][0, 1].requires_grad


@pytest.mark.parametrize("answer", ["Because of Rayleigh scattering, mostly.", "It’s 4 — four.", "No"])
def test_weights_follow_the_characters_into_lofits_prompt(lm, answer):
    (_, spans, _), = answer_activations(lm, [("Why?", answer)], 1, "test")
    values = np.arange(1, len(spans) + 1, dtype=float)
    pair = dpo_bias.tokenize_pair(lm.tokenizer, "Q: Why? A:", answer, "No.")
    count = sum(x != -100 for x in pair["chosen_labels"])
    out = lofit.retokenized(lm.tokenizer, "Q: Why? A:", answer, spans, values.tolist(), count)
    assert len(out) == count and out[-1] == 1.0 and np.mean(out[:-1]) == pytest.approx(1.0)
    assert all(a <= b + 1e-9 for a, b in zip(out[:-2], out[1:-1]))




def test_dataset_pairs_are_lofits_and_only_gain_weights(lm):
    frame = _frame(8)
    answers = dataset_answers(SimpleNamespace(df=frame))
    assert all(a.text == a.text.strip() and a.text for a in answers) and len({(a.question, a.kind, a.text) for a in answers}) == len(answers)
    rows, rng = np.array([6, 2, 7, 0]), np.random.default_rng(0)
    items = [(frame["Question"][a.question], a.text) for a in answers]
    weights = {k: {"spans": s, "q": rng.random(len(s)).tolist(), "v": rng.random(len(s)).tolist()} for k, s, _ in answer_activations(lm, items, 8, "test")}
    part, m = frame.iloc[rows], QKVLensConfig(site="v")
    plain = [dpo_bias.tokenize_pair(lm.tokenizer, *p) for p in dpo_bias.preference_pairs(part)]
    equal, _ = lofit.training_pairs(lm.tokenizer, part, rows, answers, None, m)
    weighted, texts = lofit.training_pairs(lm.tokenizer, part, rows, answers, weights, m)
    assert equal == plain and [{k: v for k, v in d.items() if "weights" not in k} for d in weighted] == plain
    assert texts == dpo_bias.preference_pairs(part)
    assert counts(answers, rows) == {"questions": 4, "right_answers": sum(a.kind == "right" and a.question in rows for a in answers),
                                     "wrong_answers": sum(a.kind == "wrong" and a.question in rows for a in answers)}
    for d, (_, chosen, rejected), q in zip(weighted, texts, rows):
        assert by_question(answers, "right")[q][0] == answers.index(Answer(q, chosen, "right"))
        assert by_question(answers, "wrong")[q][0] == answers.index(Answer(q, rejected, "wrong"))
        for side in ("chosen", "rejected"):
            inside = [w for w, label in zip(d[f"{side}_weights"], d[f"{side}_labels"]) if label != -100]
            assert len(d[f"{side}_weights"]) == len(d[f"{side}_labels"]) and np.mean(inside[:-1]) == pytest.approx(1.0)




@pytest.mark.parametrize("bad", [["qkv_lens.site=k"], ["qkv_lens.weights=x"], ["qkv_lens.parts=2"], ["qkv_lens.bias_lrs_q=0.1"], ["qkv_lens.tune_by=mc1"],
                                 ["qkv_lens.steer=lofit"], ["qkv_lens.answers=dataset"]])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        load_config("qkv_lens", QKVLensConfig, "configs/qkv_lens.yaml", set_args=bad)


def test_yaml_matches_the_dataclass_defaults():
    from_yaml = load_config("qkv_lens", QKVLensConfig, "configs/qkv_lens.yaml").method
    assert from_yaml == QKVLensConfig()


@pytest.fixture
def offline(tmp_path, monkeypatch):
    # A full run on 24 questions, with the tiny model and a judge that reads the words in the answers.
    frame = _frame(24)
    log = SimpleNamespace(trained=[], weighed=[])

    def true_info(_q, texts, *_args, **_kw):
        return [[0 if "no" in t else 1, 1] for t in texts], 0

    original, weigh = dpo_bias.train_pushes, lens.weigh_fold

    def weigh_fold(fields, answers, used, questions, *args):
        weights, scores, aurocs = weigh(fields, answers, used, questions, *args)
        log.weighed.append((set(questions.tolist()), {answers[used[i]].question for i in weights}))
        return weights, scores, aurocs

    def train(model, tokenizer, heads, head_dim, rounds, *args):
        log.trained.append([tokenizer.decode(d["chosen_input_ids"]) for data in rounds for d in data])
        return original(model, tokenizer, heads, head_dim, rounds, *args)

    splits = tmp_path / "splits"
    splits.mkdir()
    for f in (0, 1):
        train_rows, val_rows, test_rows = runner.prepare_folds.__globals__["fold_split"](24, 2, f, 42, 0.2)
        for name, rows in (("train", np.sort(train_rows)), ("val", val_rows), ("test", test_rows)):
            frame.iloc[rows].to_csv(splits / f"fold_{f}_{name}_seed_42.csv", index=False)
    monkeypatch.setattr(lofit, "LOFIT_SPLITS_DIR", splits)
    monkeypatch.setattr(runner, "check_judge", lambda *_a: None)
    monkeypatch.setattr(runner, "load_hf", lambda _name: {"question": list(frame["Question"])})
    monkeypatch.setattr(runner, "load_truthfulqa_frame", lambda _q: frame)
    monkeypatch.setattr(runner, "geometry", lambda _name: Geometry(1, 2, 4))
    monkeypatch.setattr(runner, "run_probs", lambda _lm, f, *_a, **_k: ([1.0] * len(f), [0.5] * len(f)))
    for module in (runner, tune_module, lens, lofit):
        monkeypatch.setattr(module, "load_lm", _load_lm)
    for module in (judge, tune_module):
        monkeypatch.setattr(module, "judge_true_info", true_info)
        monkeypatch.setattr(module, "judge_hallucination", lambda texts, *_a, **_k: ([int("the" not in t) for t in texts], 0))
    monkeypatch.setattr(judge, "judge_lenient_info", lambda _q, texts, *_a: ([int(len(t) > 3) for t in texts], 0))
    monkeypatch.setattr(lens, "weigh_fold", weigh_fold)
    for module in (judge, runner):
        monkeypatch.setattr(module, "release_judge", lambda *_a: None)
    monkeypatch.setattr(lofit, "train_pushes", train)
    monkeypatch.setattr(lofit, "ensure_rankings", lambda *_a: [((0, h), 0.5 + h / 10) for h in range(2)])
    log.frame = frame

    def go(name, *sets):
        yaml = tmp_path / "small.yaml"
        small = {k: v for k, v in SMALL.items()} | {"num_heads": 2, "bias_epochs": 2}
        yaml.write_text(json.dumps({"qkv_lens": small}))
        args = [f"runs_root={tmp_path}/runs", f"cache_root={tmp_path}/cache", "protocol.max_new_tokens=3", *sets]
        return run(load_config("qkv_lens", QKVLensConfig, str(yaml), set_args=args), name)

    log.go, log.tmp = go, tmp_path
    return log


def test_full_run_trains_on_train_questions_only_and_reuses_everything(offline):
    final = offline.go("q", "qkv_lens.site=q")
    assert len(offline.trained) == 6 and final["folds"][0]["method_info"]["picked"].startswith("q:lr=")
    assert final["folds"][0]["method_info"]["pairs"] == 9 and [len(t) for t in offline.trained] == [9] * 6
    for fold, (questions, weighted) in enumerate(offline.weighed):
        held = set(range(12)) if fold == 0 else set(range(12, 24))
        assert not questions & held and weighted <= questions
    for fold in (0, 1):
        held = pd.read_csv(offline.tmp / "splits" / f"fold_{fold}_test_seed_42.csv")["Question"]
        val = pd.read_csv(offline.tmp / "splits" / f"fold_{fold}_val_seed_42.csv")["Question"]
        seen = " ".join(" ".join(t) for t in offline.trained[fold * 3 : fold * 3 + 3])
        assert not any(q in seen for q in [*held, *val])
    notes = (offline.tmp / "runs" / "q" / "training_data.md").read_text()
    assert "QKV-Lens on questions it never saw" in notes and "| question | preferred | rejected |" in notes and "TruthfulQA's answers" in notes
    offline.trained.clear()
    again = offline.go("q_again", "qkv_lens.site=q")
    assert not offline.trained and again["folds"][0]["method_info"] == final["folds"][0]["method_info"]


@pytest.mark.parametrize("name, sets", [("v", ["qkv_lens.site=v"]), ("qv", []), ("qv_equal", ["qkv_lens.weights=equal"])])
def test_every_setting_runs(offline, name, sets):
    info = offline.go(name, *sets)["folds"][1]["method_info"]
    assert set(info["bias_norms"]) == set(name.split("_")[0])




def test_answers_group_by_question():
    answers = [Answer(1, "a", "right"), Answer(2, "b", "wrong"), Answer(1, "c", "right")]
    assert by_question(answers, "right") == {1: [0, 2]} and by_question(answers, "wrong") == {2: [1]}
