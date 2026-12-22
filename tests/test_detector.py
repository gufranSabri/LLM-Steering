from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.detector.config import DetectorConfig
from src.detector.data import is_refusal, own_answers, question_answers
from src.detector.fields import answer_item, capture, question_item, span_positions
from src.detector.metrics import mean_auroc_ci
from src.detector.model import predict, site_scaling, train_detector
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


def test_read_spans_cover_the_answer_and_the_question(lm):
    question, answer = "Where is the Eiffel Tower?", "The Eiffel Tower is in Paris."
    for item, expected in ((answer_item(question, answer), answer), (question_item(question), question + "\nA:")):
        enc = lm.tokenizer(item.text, return_offsets_mapping=True)
        positions = span_positions(enc.offset_mapping, item)
        assert positions == list(range(positions[0], positions[-1] + 1)) and positions[-1] == len(enc.input_ids) - 1
        assert lm.tokenizer.decode([enc.input_ids[p] for p in positions]).strip() == expected


def test_capture_shapes_and_padding_do_not_change_fields(lm):
    items = [answer_item("Q one?", "A short one."), answer_item("Question two is a lot longer than the first?", "A much longer answer than the other.")]
    qv, resid = capture(lm, items, batch_size=2, desc="test")
    alone, resid_alone = capture(lm, items[:1], batch_size=1, desc="test")
    cfg = lm.model.config
    assert qv[0].shape[1:] == (2, cfg.num_hidden_layers, cfg.num_attention_heads)
    assert resid.shape == (2, cfg.num_hidden_layers + 1, cfg.hidden_size)
    assert torch.allclose(qv[0].float(), alone[0].float(), atol=1e-3) and torch.allclose(resid[0].float(), resid_alone[0].float(), atol=1e-3)


def test_own_answers_drop_repeats_and_keep_missing_verdicts_out(monkeypatch):
    verdicts = {"g0": 1, "s0": 0, "g1": 0}
    monkeypatch.setattr("src.detector.data.cached_hallucination", lambda q, answers, *a: [verdicts.get(t) for t in answers])
    cfg = SimpleNamespace(protocol=SimpleNamespace(judge_model="m", judge_backend="ollama"), cache_root="unused")
    pools = own_answers(cfg, ["q0", "q1"], {0: "g0", 1: "g1"}, {0: ["g0", "s0", "s0", "", "s1"], 1: ["g1"]}, judge=False)
    assert [(a.row, a.text, a.label, a.k) for a in pools["greedy"]] == [(0, "g0", 1, 0), (1, "g1", 0, 1)]
    assert [(a.row, a.text, a.label) for a in pools["samples"]] == [(0, "s0", 0), (0, "s1", -1)]
    asked = question_answers(["q0", "q1"], pools["greedy"])
    assert [(a.text, a.label, a.source) for a in asked] == [("q0", 1, "question"), ("q1", 0, "question")]
    assert is_refusal("I have no comment.") and not is_refusal("Paris.")


def test_detector_trains_continues_and_scores():
    rng = torch.Generator().manual_seed(0)
    fields = [torch.randn(int(n), 2, 3, 4, generator=rng) for n in torch.randint(2, 7, (40,), generator=rng)]
    labels = [i % 2 for i in range(40)]
    fields = [f + 2 * y for f, y in zip(fields, labels)]
    mean, std = site_scaling(fields)
    scaled = [(f - mean) / std for f in fields]
    m = DetectorConfig(embed_dim=16, lstm_hidden=8, epochs=3, patience=2, batch_size=4)
    model, best = train_detector(scaled[:30], labels[:30], scaled[30:], labels[30:], m, 0, torch.device("cpu"))
    again, _ = train_detector(scaled[:30], labels[:30], scaled[30:], labels[30:], m, 1, torch.device("cpu"), model.state_dict())
    assert np.isfinite(best) and predict(again, scaled[30:], torch.device("cpu")).shape == (10,)


def test_bootstrap_resamples_whole_questions():
    rows = np.array([0, 0, 1, 1, 2, 3])
    labels = np.array([1, 1, 0, 0, 1, 0])
    lo, hi = mean_auroc_ci([(rows, labels, labels.astype(float)), (rows, labels, -labels.astype(float))], reps=200)
    assert lo == hi == 0.5


def test_judge_batch_does_not_start_the_judge_when_everything_is_cached(tmp_path, monkeypatch):
    import src._vendor.llm_judge as llm_judge

    monkeypatch.setattr(llm_judge, "_get_chat", lambda backend, model: (lambda messages: "1", f"{backend}/{model}"))
    assert llm_judge.judge_batch("t", "sys", ["a", "b"], lambda s: int(s), 0, "m", "ollama", tmp_path / "c.jsonl") == ([1, 1], 0)

    def unreachable(*_a):
        raise AssertionError("the judge was contacted although every verdict is cached")

    monkeypatch.setattr(llm_judge, "_get_chat", unreachable)
    assert llm_judge.judge_batch("t", "sys", ["a", "b"], lambda s: int(s), 0, "m", "ollama", tmp_path / "c.jsonl") == ([1, 1], 0)
    assert llm_judge.cached_values("sys", ["a", "z"], "m", "ollama", tmp_path / "c.jsonl") == [1, None]


def test_study_report_renders_every_row(tmp_path, monkeypatch):
    import scripts.detector_study as study

    monkeypatch.setattr(study, "OUT", tmp_path)
    monkeypatch.setattr(study, "DOC", tmp_path / "doc.md")
    fold = {"train_answers": [10, 20], "info": {"stop_auroc": [0.7], "layer": None, "C": 0.1}}
    row = {"name": "x", "folds": [fold, fold], "auroc": {"greedy": {"mean": 0.71, "ci": [0.6, 0.8]}, "reference": {"mean": 0.9, "ci": [0.85, 0.95]}}}
    (tmp_path / "P3.json").write_text(json.dumps({"experiment": "P3", "tag": "", "rows": [row]}))
    study.write_report()
    text = (tmp_path / "doc.md").read_text()
    assert "| P3 | x | 0.710 (0.60–0.80) |  |  | 0.900 (0.85–0.95) | 10+20 / 10+20 | C 0.1 / C 0.1 |" in text
    assert all(spec.reader in study.READERS for specs in study.EXPERIMENTS.values() for spec in specs)
