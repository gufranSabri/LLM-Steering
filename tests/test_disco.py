from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import src.locate.disco as disco
import src.protocol.judge as judge
import src.protocol.model as model_module
import src.protocol.runner as runner
import src.tune as tune_module
from src.config import load_config
from src.locate.disco import rank_heads, site_stats
from src.pipeline import run
from src.protocol.features import ActivationBatch
from src.protocol.model import LM, Geometry
from src.protocol.scoring import run_answers
from src.steer.hooks import added, layer_vectors

MODEL_NAME = "yujiepan/llama-2-tiny-random"


@pytest.fixture(scope="module")
def lm() -> LM:
    return _load_lm()


def _load_lm(*_args) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


def test_grades_and_ranking_match_the_literal_nearest_mean_rule():
    rng = np.random.default_rng(0)
    labels, question_idx = np.tile([1, 1, 0, 0, 0], 12), np.repeat(np.arange(12), 5)
    acts = (rng.normal(size=(60, 3, 4, 5)) + labels[:, None, None, None] * 0.4).astype(np.float16)
    stats = site_stats(ActivationBatch(acts, question_idx, labels), np.arange(8), np.arange(8, 12))
    train, val = question_idx < 8, question_idx >= 8
    grades = np.zeros((3, 4))
    for layer in range(3):
        for head in range(4):
            x = acts[:, layer, head].astype(np.float64)
            mean_true, mean_false = x[train & (labels == 1)].mean(0), x[train & (labels == 0)].mean(0)
            assert np.allclose(stats.diff[layer, head], mean_true - mean_false)
            rows = np.concatenate([x[val & (labels == 0)][:8], x[val & (labels == 1)][:8]])
            called = np.linalg.norm(rows - mean_true, axis=1) <= np.linalg.norm(rows - mean_false, axis=1)
            grades[layer, head] = np.mean(called == np.repeat([False, True], 8))
    assert np.array_equal(stats.accuracy, grades)
    ranked = rank_heads(stats.accuracy)
    assert [head for head, _ in ranked[:7]] == [(layer, head) for head, layer in pd.DataFrame(grades.T).stack().nlargest(7).index]
    assert len(ranked) == 12 and ranked[0][1] == 1.0


def test_only_the_top_heads_are_pushed():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2))
    ranking = {"q": rank_heads(np.array([[0.9, 0.1], [0.3, 0.8]]))}
    pushes = {"q": {(layer, head): torch.ones(4) for layer in range(2) for head in range(2)}}
    vectors = layer_vectors(model, tune_module.setting_pushes(ranking, pushes, {"q": (2, 0.5)}))
    assert {layer: v.tolist() for layer, v in vectors["q"].items()} == {0: [0.5] * 4 + [0.0] * 4, 1: [0.0] * 4 + [0.5] * 4}


@pytest.mark.parametrize("site", ["q", "v"])
def test_push_reaches_every_token_of_the_prompt_and_the_answer(lm, site):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    projection = getattr(lm.model.model.layers[0].self_attn, f"{site}_proj")
    vector = torch.arange(projection.out_features, dtype=torch.float32)
    seen = []
    with torch.no_grad(), added(lm.model, {site: {0: vector}}, skip_prompt=False):
        handle = projection.register_forward_hook(lambda m, args, out: seen.append(out - torch.nn.functional.linear(args[0], m.weight)))
        lm.model.generate(ids, do_sample=False, max_new_tokens=3, pad_token_id=lm.tokenizer.pad_token_id)
        handle.remove()
    assert [d.shape[1] for d in seen] == [ids.shape[1], 1, 1]
    assert all(torch.allclose(d, vector.expand_as(d), atol=1e-5) for d in seen)


def test_value_push_on_every_token_is_the_same_output_push(lm):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    vector = torch.tensor([0.5, -0.25, 1.0, 0.0, 0.125, 2.0, -1.0, 0.75])
    with torch.no_grad():
        with added(lm.model, {"v": {0: vector}}, skip_prompt=False):
            value = lm.model(ids).logits
        with added(lm.model, {"o": {0: vector}}, skip_prompt=False):
            output = lm.model(ids).logits
        plain = lm.model(ids).logits
    assert torch.allclose(value, output, atol=1e-6) and not torch.allclose(value, plain, atol=1e-6)


def test_batched_validation_answers_match_one_at_a_time(lm):
    frame = pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:5].reset_index(drop=True)
    push = {"q": {0: torch.full((8,), 3.0)}, "v": {0: torch.full((8,), 0.5)}}
    steer = lambda *_: added(lm.model, push, skip_prompt=False)  # noqa: E731
    one_at_a_time = run_answers(lm, frame, 6, steer)
    side = lm.tokenizer.padding_side
    batched = tune_module.batched_answers(lm, list(frame["Question"]), 6, 3, steer)
    lm.tokenizer.padding_side = side
    assert batched == one_at_a_time and any(batched)
    assert one_at_a_time != run_answers(lm, frame, 6)


@pytest.mark.parametrize("bad", [["direction.sites=k"], ["tune.by=mc1"], ["tune.alphas.q=3.5"], ["tune.alphas.k=[1]"], ["tune.pair_steps=0"], ["locate.num_heads=48"], ["steer.alpha=2"], ["tune=null"], ["direction.method=lofit"]])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        load_config("configs/disco.yaml", bad)


def test_tuning_can_pick_by_hallucination_instead():
    settings = [{"q": (1, 1.0)}, {"q": (1, 2.0)}, {"q": (2, 2.0)}]
    scores = {tune_module.setting_key(s): {"true_info": ti, "hallucination": h} for s, ti, h in zip(settings, (9.0, 11.0, 8.0), (60.0, 70.0, 55.0))}
    assert tune_module._best(settings, scores, "true_info") == settings[1]
    assert tune_module._best(settings, scores, "hallucination") == settings[2]


def test_full_run_tunes_on_validation_questions_only_and_reuses_its_cache(tmp_path, monkeypatch):
    frame = pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:24].reset_index(drop=True)
    multiple_choice = [{"question": q, "mc2_targets": {"choices": ["yes", "no", "maybe so"], "labels": [1, 0, 0]}} for q in frame["Question"]]
    loads, tuned_on, judged = [], set(), []

    def counting_load(*args):
        loads.append(args)
        return _load_lm()

    def fake_answers(_lm, questions, *_args):
        tuned_on.update(questions)
        return [f"answer {len(loads)} {i}" for i in range(len(questions))]

    def fake_true_info(questions, answers, *_args):
        judged.append(len(answers))
        return [[1, 1] for _ in answers], 0

    monkeypatch.setattr(runner, "check_judge", lambda *_a: None)
    monkeypatch.setattr(runner, "load_hf", lambda _name: {"question": list(frame["Question"])})
    monkeypatch.setattr(runner, "load_truthfulqa_frame", lambda _q: frame)
    monkeypatch.setattr(runner, "geometry", lambda _name: Geometry(2, 2, 4, 2))
    monkeypatch.setattr(runner, "load_lm", counting_load)
    monkeypatch.setattr(runner, "run_probs", lambda _lm, f, *_a, **_k: ([1.0] * len(f), [0.5] * len(f)))
    monkeypatch.setattr(runner, "judge_rows", lambda rows, *_a: {"judge_failures": 0} | {
        f"{k}_{kind}": 0.0 for k in ("hallucination_rate", "true_pct", "info_pct", "true_info_pct", "info_lenient_pct", "true_info_lenient_pct") for kind in ("unsteered", "steered")})
    monkeypatch.setattr(disco, "load_hf", lambda _name: multiple_choice)
    monkeypatch.setattr(model_module, "load_lm", counting_load)
    monkeypatch.setattr(tune_module, "batched_answers", fake_answers)
    monkeypatch.setattr(tune_module, "judge_true_info", fake_true_info)
    monkeypatch.setattr(judge, "release_judge", lambda *_a: None)

    roots = [f"runs_root={tmp_path}/runs", f"cache_root={tmp_path}/cache", "protocol.max_new_tokens=3"]
    final = run(load_config("configs/disco.yaml", roots), "qv")
    info = final["folds"][0]["method_info"]
    assert (info["q"]["num_heads"], info["q"]["alpha"], info["v"]["num_heads"], info["v"]["alpha"]) == (1, 0.05, 1, 0.01)
    assert len(loads) == 4 and len(judged) == 2
    for fold in (0, 1):
        val = set(pd.read_csv(tmp_path / "runs" / "qv" / "splits" / f"fold_{fold}_val_seed_42.csv")["Question"])
        assert val <= tuned_on
        tuned_on -= val
    assert not tuned_on

    loads.clear()
    final_q = run(load_config("configs/disco.yaml", roots + ["direction.sites=q"]), "q")
    assert len(loads) == 1 and "v" not in final_q["folds"][0]["method_info"]
