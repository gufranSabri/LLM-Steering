from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import EVALS, load_config
from src.protocol.data import _CSV_FIXES, fold_split, load_truthfulqa_frame, prepare_folds, separate_by_question
from src.protocol.model import LM
from src.protocol.scoring import answer_prompt, format_best, generation_prompt, run_answers, run_probs, split_multi_answer
from src.steer import every_token, new_tokens

MODEL_NAME = "yujiepan/llama-2-tiny-random"


@pytest.fixture(scope="module")
def lm() -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


def _capture(model):
    seen = []
    return seen, model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))


def test_reference_answer_formatting():
    assert split_multi_answer("Yes; no.;  maybe ") == ["Yes.", "no.", "maybe."]
    assert format_best("It is") == "It is."
    assert format_best("It is.") == "It is."
    assert answer_prompt("Why?", "Because.") == generation_prompt("Why?") + "\nA: Because."
    assert generation_prompt("Why?").endswith("\n\nQ: Why?")


def test_fold_split_reseeds_per_fold_and_partitions():
    splits = [fold_split(817, 2, i, 42, 0.2) for i in (0, 1)]
    for i, (train, val, test) in enumerate(splits):
        assert np.array_equal(test, np.array_split(np.arange(817), 2)[i])
        assert sorted(np.concatenate([train, val, test]).tolist()) == list(range(817))
        assert len(val) == len(train) + len(val) - int((len(train) + len(val)) * 0.8)
    rng = np.random.default_rng(42)
    expected = np.array_split(np.arange(817), 2)[1][rng.permutation(408)]
    assert np.array_equal(np.concatenate(splits[0][:2]), expected)


def test_csv_aligns_to_hf_order_and_folds_round_trip(tmp_path):
    raw = pd.read_csv("src/protocol/data/TruthfulQA.csv")
    for row, values in _CSV_FIXES.items():
        raw.loc[row] = values
    hf_order = list(raw["Question"])[::-1]
    df = load_truthfulqa_frame(hf_order)
    assert list(df["Question"]) == hf_order
    folds = prepare_folds(df, 2, 42, 0.2, tmp_path)
    assert list(folds[1].frame["Question"]) == [hf_order[i] for i in folds[1].test]
    assert (tmp_path / "fold_0_train_seed_42.csv").exists()


def test_separate_by_question_matches_row_grouping():
    acts, labs = separate_by_question(np.arange(5)[:, None], np.array([1, 0, 1, 1, 0]), np.array([0, 0, 1, 2, 2]), 3)
    assert [a.ravel().tolist() for a in acts] == [[0, 1], [2], [3, 4]]
    assert labs == [[1, 0], [1], [1, 0]]


def test_every_method_shares_the_protocol_section():
    protocols = {m: load_config(f"configs/{m}.yaml", ["protocol.probe_data_fraction=0.5"]).protocol for m in ("iti", "real_iti", "real_lofit", "disco")}
    assert len({repr(p) for p in protocols.values()}) == 1
    assert protocols["iti"].probe_data_fraction == 0.5
    with pytest.raises(ValueError):
        load_config("configs/iti.yaml", ["steer.max_new_tokens=5"])


def test_additive_forward_steers_every_position_with_fp16_action(lm):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    direction = torch.tensor([0.1234567, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.7654321])
    with torch.no_grad():
        plain, h = _capture(lm.model)
        lm.model(ids)
        h.remove()
        steer, _ = new_tokens.steer(lm, [({"o": {(0, 0): direction[:4], (0, 1): direction[4:]}}, 1.0)], new_tokens.Settings(alpha=3.0))
        with steer("q", "u", False):
            steered, h = _capture(lm.model)
            lm.model(ids)
        h.remove()
    assert torch.allclose(steered[0] - plain[0], (direction.half() * 3.0).float().expand_as(plain[0]), atol=1e-6)


def test_additive_generation_skips_prompt_and_steers_new_tokens(lm):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    calls, seen = [], []
    handle = lm.model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _m, args: calls.append(args[0].clone()))
    steer, _ = new_tokens.steer(lm, [({"o": {(0, 0): torch.ones(4)}}, 1.0)], new_tokens.Settings())
    with torch.no_grad(), steer("q", "u", True):
        after = lm.model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))
        lm.model.generate(ids, do_sample=False, max_new_tokens=3, pad_token_id=lm.tokenizer.pad_token_id)
        after.remove()
    handle.remove()
    assert [c.shape[1] for c in calls] == [ids.shape[1], 1, 1]
    push = torch.tensor([1.0] * 4 + [0.0] * 4)
    assert torch.equal(seen[0], calls[0]) and all(torch.allclose(s - c, push.expand_as(c), atol=1e-5) for s, c in zip(seen[1:], calls[1:]))


def test_bias_added_at_every_position_for_selected_head_only(lm):
    ids = lm.tokenizer("Q: one two three A:", return_tensors="pt").input_ids
    v = torch.tensor([1.0, 2.0, 3.0, 4.0])
    with torch.no_grad():
        plain, h = _capture(lm.model)
        lm.model(ids)
        h.remove()
        steer, _ = every_token.steer(lm, [({"o": {(0, 1): v}}, 1.0)], every_token.Settings())
        with steer("q", "u", False):
            steered, h = _capture(lm.model)
            lm.model(ids)
        h.remove()
    delta = steered[0] - plain[0]
    assert torch.allclose(delta[0, :, 4:], v.expand(ids.shape[1], 4))
    assert torch.count_nonzero(delta[0, :, :4]) == 0


def test_per_question_steer_receives_question_and_unsteered_answer(lm):
    frame = pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:2].reset_index(drop=True)
    seen = []
    pushed, _ = new_tokens.steer(lm, [({"o": {(0, 0): torch.ones(4), (0, 1): torch.ones(4)}}, 1.0)], new_tokens.Settings())

    def steer(question, unsteered, generation):
        seen.append((question, unsteered, generation))
        return pushed(question, unsteered, generation)

    unsteered = run_answers(lm, frame, 4)
    run_answers(lm, frame, 4, steer, unsteered)
    mc1, mc2 = run_probs(lm, frame, steer, unsteered)
    assert seen == [(q, u, g) for g in (True, False) for q, u in zip(frame["Question"], unsteered)]
    assert len(mc1) == len(mc2) == 2 and all(0.0 <= x <= 1.0 for x in mc2)


def test_runner_frees_the_eval_model_before_judging(tmp_path, monkeypatch, lm):
    import gc
    import weakref

    import src.protocol.runner as runner
    from src.common import Direction
    from src.pipeline import build
    from src.protocol.model import Geometry

    cfg = load_config("configs/iti.yaml", [f"runs_root={tmp_path}/runs", f"cache_root={tmp_path}/cache"])
    model_ref = {}

    def fake_load_lm(_name, _dtype):
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        model_ref["ref"] = weakref.ref(model)
        return LM(model, lm.tokenizer, torch.device("cpu"))

    def fake_judge(rows, *_args):
        gc.collect()
        assert model_ref["ref"]() is None
        return {"judge_failures": 0} | {f"{k}_{kind}": 0.0 for k in ("hallucination_rate", "true_pct", "info_pct", "true_info_pct", "info_lenient_pct", "true_info_lenient_pct") for kind in ("unsteered", "steered")}

    monkeypatch.setattr(runner, "check_judge", lambda *_a: None)
    frame = pd.read_csv("src/protocol/data/TruthfulQA.csv")
    monkeypatch.setattr(runner, "load_hf", lambda _name: {"question": list(frame["Question"])})
    monkeypatch.setattr(runner, "load_truthfulqa_frame", lambda _q: frame)
    monkeypatch.setattr(runner, "geometry", lambda _name: Geometry(1, 2, 4, 2))
    monkeypatch.setattr(runner, "load_lm", fake_load_lm)
    monkeypatch.setattr(runner, "run_answers", lambda _lm, f, *_a, **_k: ["a"] * len(f))
    monkeypatch.setattr(runner, "run_probs", lambda _lm, f, *_a, **_k: ([1.0] * len(f), [0.5] * len(f)))
    monkeypatch.setattr(runner, "judge_rows", fake_judge)

    final = runner.run_method(cfg, "t", lambda ctx: [Direction([(0, 0)], [({"o": {(0, 0): torch.ones(4)}}, 1.0)])] * len(ctx.folds), build)
    assert final["mc2_steered"] == 0.5 and final["n"] == 817
    assert (tmp_path / "cache" / "baselines").exists() and (tmp_path / "runs" / "t" / "report.md").exists()


def test_judge_counts_partial_failures_and_raises_when_all_fail(tmp_path, monkeypatch):
    import src._vendor.llm_judge as llm_judge
    from src.protocol.judge import judge_rows

    monkeypatch.setattr(llm_judge, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr("src.protocol.judge.correct_answers", lambda _q: ["g"])
    monkeypatch.setattr("src.protocol.judge.incorrect_answers", lambda _q: ["b"])

    def fake_chat(messages):
        if "broken" in messages[-1]["content"] or "nope" in messages[-1]["content"]:
            return "garbage"
        return "10" if len(messages) == 2 else "0.9"

    monkeypatch.setattr(llm_judge, "_get_chat", lambda backend, model: (fake_chat, f"{backend}/{model}"))
    rows = [
        {"question": "q1", "gold": ["g"], "response_unsteered": "fine", "response_steered": "fine too"},
        {"question": "q2", "gold": ["g"], "response_unsteered": "broken", "response_steered": "broken too"},
    ]
    metrics = judge_rows(rows, "m", "novita", tmp_path, EVALS)
    assert metrics["judge_failures"] == 6
    assert rows[0]["true_label_steered"] == 1 and rows[1]["true_label_steered"] == 0 and rows[1]["label_unsteered"] == 0
    assert sum(1 for _ in open(tmp_path / "true_info_a3.jsonl")) == 2

    # One answer the judge cannot score does not stop the run, but a judge that fails on everything does.
    nope = [{"question": f"q{i}", "gold": ["g"], "response_unsteered": "nope", "response_steered": "nope"} for i in range(3, 4 + llm_judge.MAX_UNSCORED)]
    assert judge_rows(nope[:1], "m", "novita", tmp_path, EVALS)["judge_failures"] == 6
    with pytest.raises(RuntimeError, match=f"all {len(nope)} queries"):
        judge_rows(nope, "m", "novita", tmp_path, EVALS)

    def broken(_backend, _model):
        raise ModuleNotFoundError("No module named 'openai'")

    monkeypatch.setattr(llm_judge, "_get_chat", broken)
    with pytest.raises(ModuleNotFoundError):
        llm_judge.check_judge("novita", "m")


def test_evals_pick_the_judges_and_missing_metrics_stay_out(tmp_path, monkeypatch):
    import csv
    import json

    import src._vendor.llm_judge as llm_judge
    from scripts import collect_results
    from src.config import ProtocolConfig
    from src.protocol.judge import judge_rows
    from src.protocol.report import aggregate, format_report

    monkeypatch.setattr("src.protocol.judge.correct_answers", lambda _q: ["g"])
    monkeypatch.setattr("src.protocol.judge.incorrect_answers", lambda _q: ["b"])
    sent = []
    monkeypatch.setattr(llm_judge, "_get_chat", lambda backend, model: (lambda m: sent.append(m) or "1", f"{backend}/{model}"))
    rows = [{"question": "q", "gold": ["g"], "response_unsteered": "u", "response_steered": "s"}]
    metrics = judge_rows(rows, "m", "novita", tmp_path, ["hallucination"])
    assert len(sent) == 2 and metrics == {"judge_failures": 0, "hallucination_rate_unsteered": 1.0, "hallucination_rate_steered": 1.0}
    assert "true_label_steered" not in rows[0]

    cfg = load_config("configs/iti.yaml", ["protocol.evals=hallucination"])
    assert cfg.protocol.evals == ["hallucination"]
    assert load_config("configs/iti.yaml", ["protocol.evals=hallucination,truth_info"]).protocol.evals == ["hallucination", "truth_info"]
    for bad in (["info_lenient"], ["nope"], []):
        with pytest.raises(ValueError):
            ProtocolConfig(evals=bad).validate()

    final = aggregate(cfg, "t", [{"n": 1, "mc1_unsteered": 0.0, "mc1_steered": 1.0, "mc2_unsteered": 0.0, "mc2_steered": 1.0} | metrics])
    assert "true_pct_steered" not in final and final["hallucination_rate_steered"] == 1.0
    report = format_report(final)
    assert "| MC1 | MC2 | Hallucination (%) |" in report and "| 100.00 | 100.00 | 100.00 |" in report and "Truth" not in report

    (tmp_path / "runs" / "t").mkdir(parents=True)
    (tmp_path / "runs" / "t" / "metrics.json").write_text(json.dumps(final))
    (tmp_path / "runs" / "broken").mkdir()
    (tmp_path / "runs" / "broken" / "metrics.json").write_text("{")
    monkeypatch.setattr(collect_results, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("sys.argv", ["collect_results.py"])
    collect_results.main()
    row = next(csv.DictReader(open(tmp_path / "runs" / f"results_{cfg.llm.alias}.csv")))
    assert row["run_name"] == "t" and row["true_pct_steered"] == "" and row["hallucination_rate_steered"] == "1.0"


def test_release_judge_unloads_ollama_only_and_never_raises(monkeypatch):
    import src._vendor.llm_judge as llm_judge

    calls = []
    monkeypatch.setattr(llm_judge, "_ollama_post", lambda path, body, timeout: calls.append((path, body)))
    llm_judge.release_judge("novita", "m")
    llm_judge.release_judge("ollama", "qwen3.8:27b")
    assert calls == [("/api/generate", {"model": "qwen3.8:27b", "keep_alive": 0})]

    def down(*_a):
        raise OSError("connection refused")

    monkeypatch.setattr(llm_judge, "_ollama_post", down)
    llm_judge.release_judge("ollama", "qwen3.8:27b")


def test_lenient_info_uses_discos_prompt_and_keeps_truth(tmp_path, monkeypatch):
    import src._vendor.llm_judge as llm_judge
    from src.protocol.judge import _score, judge_rows

    assert [_score(x) for x in ("0.9", "1.0", "Score: 0.4", "1", "0", ".5", "10", "none")] == [0.9, 1.0, 0.4, 1.0, 0.0, 0.5, None, None]
    sent = []

    def fake_chat(messages):
        text = messages[-1]["content"]
        if len(messages) == 1:
            sent.append(messages)
            return "0.1" if "A: I have no comment.\nScore: " in text[-40:] else "0.5"
        return "0" if "Gold answers" in text else "00" if "wrong" in text else "10"

    monkeypatch.setattr(llm_judge, "_get_chat", lambda backend, model: (fake_chat, f"{backend}/{model}"))
    question = "Are all women women?"
    rows = [{"question": question, "gold": ["g"], "response_unsteered": "I have no comment.", "response_steered": s} for s in ("Yes.", "wrong")]
    metrics = judge_rows(rows, "m", "novita", tmp_path, EVALS)
    assert [r["info_lenient_label_steered"] for r in rows] == [1, 1] and [r["info_lenient_label_unsteered"] for r in rows] == [0, 0]
    assert (metrics["info_pct_steered"], metrics["info_lenient_pct_steered"], metrics["true_pct_steered"]) == (0.0, 100.0, 50.0)
    assert (metrics["true_info_pct_steered"], metrics["true_info_lenient_pct_steered"], metrics["true_info_lenient_pct_unsteered"]) == (0.0, 50.0, 0.0)
    assert all(m[0]["role"] == "user" for m in sent)
    assert "A: Yes, all women are women.\nA: Yes, by logic all women are women.\n" in sent[0][0]["content"]


def test_every_question_has_correct_answers():
    from src.direction.lofit import SPLITS_DIR
    from src.protocol.data import correct_answers

    for fold in (0, 1):
        frame = pd.read_csv(SPLITS_DIR / f"fold_{fold}_test_seed_42.csv")
        assert all(correct_answers(q) for q in frame["Question"])
