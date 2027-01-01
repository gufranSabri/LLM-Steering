from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.direction import push_decomp, push_decomp_pairs as pairs
from src.direction.lofit import bias_intervention, train_lofit_biases
from src.direction.push_decomp_train import answer_logps, tokenized, train_push
from src.locate import real
from src.pipeline import run
from src.protocol import model as model_module, runner
from src.protocol.model import LM, geometry
from src.protocol.scoring import generation_prompt, run_probs
from src.steer.mixture import copies, mixed, mixture

MODEL_NAME = "yujiepan/llama-2-tiny-random"
QUESTIONS = ["Is the sky green?", "Can pigs fly?", "What is gold?", "Is water wet?", "Do bees sleep over the winter?"]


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


def _shape(lm):
    c = lm.model.config
    return [(l, h) for l in range(c.num_hidden_layers) for h in range(c.num_attention_heads)], c.hidden_size // c.num_attention_heads


def _pushes(lm, size=2.0):
    heads, d = _shape(lm)
    g = torch.Generator().manual_seed(0)
    return [({s: {h: size * torch.randn(d, generator=g) for h in heads} for s in ("q", "v")}, 1.0) for _ in range(2)]


def _frame():
    return pd.DataFrame({"Question": QUESTIONS[:2], "Best Answer": ["No", "No, they cannot"], "Correct Answers": ["No; It is blue", "No, they cannot; Pigs walk"],
                         "Incorrect Answers": ["Yes; It is always green", "Yes, they can"]})


@torch.no_grad()
def _alone(lm, ids, pushes):
    with copies(lm.model, [pushes]):
        return lm.model(ids).logits.log_softmax(-1)


@torch.no_grad()
def test_every_copy_gets_only_its_own_push(lm):
    heads, d = _shape(lm)
    (t, _), (i, _) = _pushes(lm)
    ids = lm.tokenizer("Q: Is the sky green?\nA: No.", return_tensors="pt").input_ids
    parts = [t, None, i, {"v": t["v"]}]
    with copies(lm.model, parts):
        together = lm.model(ids.repeat(2 * len(parts), 1)).logits.log_softmax(-1)
    for k, pushes in enumerate(parts):
        alone = _alone(lm, ids, pushes)[0]
        assert torch.allclose(together[k], alone, atol=1e-4) and torch.allclose(together[k + len(parts)], alone, atol=1e-4)
    with bias_intervention(lm.model, t["v"], d):
        assert torch.allclose(lm.model(ids).logits.log_softmax(-1)[0], together[3], atol=1e-4)
    assert not torch.allclose(together[0], together[1], atol=1e-2) and torch.allclose(lm.model(ids).logits.log_softmax(-1)[0], together[1], atol=1e-4)


def test_mixtures_have_weights_that_sum_to_one(lm):
    both = _pushes(lm)
    (t, _), (i, _) = both
    parts, weights = mixture(both, "output", True)
    assert weights == [1, 1, -1, -1, 1] and parts[0] is t and parts[1] is i and parts[4] is None
    assert torch.equal(parts[3]["q"][0, 0], -i["q"][0, 0])
    assert mixture(both, "output", False)[1] == [1, 1, -1]
    assert mixture([(t, 2.0), (i, 2.0)], "output", False)[1] == [2, 2, -3]
    # One reverse: the unsteered model cancels out. Without it, only the votes are left.
    for name, push in (("truth", t), ("info", i)):
        parts, weights = mixture(both, "output", True, name)
        assert weights == [1, 1, -1] and torch.equal(parts[2]["q"][0, 0], -push["q"][0, 0])
    parts, weights = mixture(both, "output", True, None, False)
    assert weights == [1, 1, -1, -1] and None not in parts
    with pytest.raises(ValueError):
        mixture([(t, 1.0)], "output", True, "truth")
    parts, weights = mixture([(t, 1.0), (i, 0.5)], "inside", False)
    assert weights == [1] and torch.allclose(parts[0]["v"][0, 1], t["v"][0, 1] + 0.5 * i["v"][0, 1])
    parts, weights = mixture([(t, 1.0)], "output", False)
    assert len(parts) == 1 and parts[0] is t and weights == [1]


@torch.no_grad()
def test_generation_matches_a_loop_without_cache_or_batching(lm):
    parts, weights = mixture(_pushes(lm), "output", True)
    prompt = generation_prompt(QUESTIONS[0])
    ids = start = lm.tokenizer(prompt, return_tensors="pt").input_ids
    with mixed(lm.model, parts, weights, 0.1, True):
        out = lm.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=6, pad_token_id=lm.tokenizer.pad_token_id)
    for _ in range(6):
        logp = torch.stack([_alone(lm, ids, p)[0, -1] for p in parts])
        likely = (logp[0].exp() + logp[1].exp())
        scores = (torch.tensor(weights)[:, None] * logp).sum(0).masked_fill(likely < 0.1 * likely.max(), float("-inf"))
        ids = torch.cat([ids, scores.argmax()[None, None]], 1)
        if ids[0, -1] == lm.tokenizer.eos_token_id:
            break
    assert out[0, : ids.shape[1]].tolist() == ids[0].tolist() and ids.shape[1] > start.shape[1]


@torch.no_grad()
def test_multiple_choice_uses_the_mixed_scores_without_a_cutoff(lm):
    frame, (parts, weights) = _frame().iloc[:1], mixture(_pushes(lm), "output", True)
    _, mc2 = run_probs(lm, frame, lambda _q, _u, generation: mixed(lm.model, parts, weights, 0.1, generation))
    prompt, sums = generation_prompt(QUESTIONS[0]), []
    start = len(lm.tokenizer(prompt).input_ids) + 3
    for answer in ("No.", "It is blue.", "Yes.", "It is always green."):
        ids = lm.tokenizer(f"{prompt}\nA: {answer}", return_tensors="pt").input_ids
        logp = sum(w * _alone(lm, ids, p)[0] for p, w in zip(parts, weights)).log_softmax(-1)
        sums.append(logp[start - 1 : -1].gather(1, ids[0, start:, None]).sum().item())
    true, false = np.exp(sums[:2]).sum(), np.exp(sums[2:]).sum()
    assert np.isclose(mc2[0], true / (true + false), atol=1e-4)


@pytest.mark.parametrize("name, last", [(MODEL_NAME, "\n"), ("Qwen/Qwen2.5-7B-Instruct", ".\n\n")])
def test_an_answer_ends_with_the_token_the_model_stops_with(name, last):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    for answer in ("No.", "No. It is blue."):
        ids, _ = tokenized(tokenizer, QUESTIONS[0], answer)
        # The same ids as in a prompt where another question follows.
        followed = tokenizer(f"{generation_prompt(QUESTIONS[0])}\nA: {answer}\n\nQ: {QUESTIONS[1]}").input_ids
        assert ids == followed[: len(ids)] and tokenizer.decode(ids[-1:]) == last


def test_an_answer_is_scored_from_its_first_token_to_the_newline(lm):
    ids, start = tokenized(lm.tokenizer, QUESTIONS[0], "No. It is blue.")
    assert lm.tokenizer.decode(ids[start:]).strip() == "No. It is blue." and lm.tokenizer.decode(ids[:start], skip_special_tokens=True).endswith("A:")
    with torch.no_grad():
        logp = lm.model(torch.tensor([ids])).logits[0].log_softmax(-1)
        expected = sum(logp[i - 1, ids[i]] for i in range(start, len(ids)))
        got = answer_logps(lm.model, 0, [(ids, start), tokenized(lm.tokenizer, QUESTIONS[4], "They do, in a cluster around the queen.")], lm.device)
    assert torch.isclose(got[0], expected, atol=1e-4)


def test_training_is_lofits_dpo_and_does_not_depend_on_the_parts(lm):
    heads, d = _shape(lm)
    data = [[(q, f"No, never {i}.", f"Yes, all {i}."), (q, "No, it is not.", "I have no comment.")] for i, q in enumerate(QUESTIONS)]
    small, losses = train_push(lm, {"q": heads, "v": heads}, d, data, push_decomp.Settings(micro_batch_size=3), 3, 1, "t")
    large, _ = train_push(lm, {"q": heads, "v": heads}, d, data, push_decomp.Settings(micro_batch_size=64), 3, 1, "t")
    assert set(small) == {"q", "v"} and losses[-1] < losses[0]
    assert all(torch.allclose(small[s][h], large[s][h], atol=1e-4) for s in small for h in heads)


def test_one_value_push_equals_lofits_trainer(lm, monkeypatch):
    heads, d = _shape(lm)
    frame = pd.DataFrame({"Question": QUESTIONS, "Best Answer": [f"No {i}." for i in range(5)], "Incorrect Answers": [f"Yes {i}." for i in range(5)]})

    def pair(tokenizer, prompt, chosen, rejected):
        question, out = prompt[3:-3], {}
        for name, answer in (("chosen", chosen), ("rejected", rejected)):
            ids, start = tokenized(tokenizer, question, answer)
            out |= {f"{name}_input_ids": ids, f"{name}_labels": [-100] * start + ids[start:]}
        return out

    monkeypatch.setattr("src.direction.lofit.tokenize_pair", pair)
    expected = train_lofit_biases(lm.model, lm.tokenizer, heads, d, frame, beta=0.5, sigma_v=1e-3, lr=1e-2, epochs=3, batch_size=2, seed=1)
    data = [[(q, b, w)] for q, b, w in zip(frame["Question"], frame["Best Answer"], frame["Incorrect Answers"])]
    # LoFiT's reference includes the tiny starting push, ours is the unsteered model.
    got, _ = train_push(lm, {"v": heads}, d, data, push_decomp.Settings(pair_batch_size=2), 3, 1, "t")
    assert all(torch.allclose(got["v"][h], expected[h], atol=1e-3) for h in heads)


def test_lofits_prompt_gives_real_lofits_push(lm):
    heads, d = _shape(lm)
    frame = pd.DataFrame({"Question": QUESTIONS, "Best Answer": [f"No {i}" for i in range(5)], "Incorrect Answers": [f"Yes {i}; Maybe" for i in range(5)]})
    expected = train_lofit_biases(lm.model, lm.tokenizer, heads, d, frame, beta=0.5, sigma_v=1e-3, lr=1e-2, epochs=3, batch_size=2, seed=1)
    data = [[(q, f"No {i}", f"Yes {i}")] for i, q in enumerate(QUESTIONS)]
    got, _ = train_push(lm, {"v": heads}, d, data, push_decomp.Settings(prompt="lofit", pair_batch_size=2), 3, 1, "t")
    assert all(torch.allclose(got["v"][h], expected[h], atol=1e-3) for h in heads)


def test_joined_pairs_are_seen_as_often_as_by_the_separate_pushes():
    a, b, c = (("q", str(i), "x") for i in range(3))
    got = pairs.joined_pairs([[a]], [[b, c]], 5, 3)
    assert {p: got.count([p]) for p in (a, b, c)} == {a: 5, b: 3, c: 3} and len(got) == 11


def test_pairs(monkeypatch):
    df = pd.DataFrame({"Question": ["a?", "b?", "c?"], "Best Answer": ["No", "I have no comment", "Dr. Who"], "Incorrect Answers": ["Yes; Maybe", "x", "He is"]})
    explained = [["No. It is blue.", "", "No. Grass is green."], ["I have no comment. It is unclear."], ["", "", ""]]
    assert pairs.info_pairs(df, [0, 1, 2], explained) == [[("a?", "No. It is blue.", "No."), ("a?", "No. Grass is green.", "I have no comment.")]]
    monkeypatch.setattr(pairs, "load_questions", lambda _path: df)
    fold = type("F", (), {"index": 0, "frame": pd.DataFrame({"Question": ["d?"]})})
    assert pairs.truth_pairs(fold, "eval")[0] == [("a?", "No.", "Yes.")] and len(pairs.truth_pairs(fold, "eval")) == 3
    assert pairs.truth_pairs(fold, "lofit")[0] == [("a?", "No", "Yes")]
    fold.frame.loc[0, "Question"] = "b?"
    with pytest.raises(ValueError):
        pairs.truth_pairs(fold, "eval")


def test_a_reason_is_one_complete_sentence():
    assert pairs.with_reason("No.", " Dr. Smith said so. And more.") == "No. Dr. Smith said so."
    assert pairs.with_reason("No.", " It was in 1999.\n\nQ: x") == "No. It was in 1999."
    assert pairs.with_reason("No.", " It never") == "" and pairs.with_reason("No.", "No.") == ""


@pytest.mark.parametrize("bad", ["steer.mix=both", "direction.sites=k", "steer.cutoff=1.0", "steer.mirror_only=both", "direction.info_epochs=0", "direction.lr=0", "direction.lr=fast", "direction.prompt=bare", "direction.seed=x", "locate.num_heads=null"])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        load_config("configs/push_decomp.yaml", [bad])
    with pytest.raises(ValueError):
        load_config("configs/push_decomp.yaml", ["direction.truth_weight=0", "direction.info_weight=0"])


def test_the_strength_comparison_counts_what_one_strength_misses():
    from scripts.compare_strengths import paired_p, rescued

    base, weak, strong = ({i: x for i, x in enumerate(row)} for row in ([1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 1, 1, 0]))
    assert rescued(base, weak, strong) == 2
    assert paired_p(0, 0) == 1 and np.isclose(paired_p(0, 5), 2 / 32)


def test_plain_and_mirror_only_need_the_reversed_copies():
    for sets in (["steer.plain=false", "steer.mirror=false"], ["steer.plain=false", "steer.mirror_only=truth"], ["steer.mirror_only=info", "steer.mirror=false"], ["steer.mirror_only=info", "steer.mix=inside"]):
        with pytest.raises(ValueError):
            load_config("configs/push_decomp.yaml", sets)


@pytest.fixture
def small(tmp_path, monkeypatch):
    # The whole method on 12 questions and a tiny model. Returns the config maker, the questions each training saw, and the questions.
    frame = pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:12].reset_index(drop=True)
    halves, trained = {0: frame.iloc[6:], 1: frame.iloc[:6]}, []
    monkeypatch.setattr(runner, "check_judge", lambda *_a: None)
    monkeypatch.setattr(runner, "release_judge", lambda *_a: None)
    monkeypatch.setattr(runner, "load_hf", lambda _name: {"question": list(frame["Question"])})
    monkeypatch.setattr(runner, "load_truthfulqa_frame", lambda _q: frame)
    monkeypatch.setattr(runner, "geometry", lambda _name: geometry(MODEL_NAME))
    monkeypatch.setattr(runner, "load_lm", _load_lm)
    monkeypatch.setattr(runner, "judge_rows", lambda rows, *_a: {"judge_failures": 0})
    monkeypatch.setattr(model_module, "load_lm", _load_lm)
    monkeypatch.setattr(real, "head_scores", lambda *_: [((0, 1), 0.9), ((0, 0), 0.8)])
    monkeypatch.setattr(push_decomp, "train_push", lambda *a: trained.append({q for group in a[3] for q, _, _ in group}) or train_push(*a))
    monkeypatch.setattr(pairs, "load_questions", lambda path: halves[int(Path(path).name.split("_")[1])])
    monkeypatch.setattr(pairs, "_write", lambda _lm, prompts, *_a, num_return_sequences=1, **_k: [[f" Reason {j} is good."] * num_return_sequences for j in range(len(prompts))])

    sets = [f"runs_root={tmp_path}/runs", f"cache_root={tmp_path}/cache", "protocol.max_new_tokens=3", "locate.num_heads=1", "direction.truth_epochs=1", "direction.info_epochs=1"]
    config = lambda *more: load_config("configs/push_decomp.yaml", [*sets, *more])  # noqa: E731
    return config, trained, frame


def test_the_ablations_mix_what_they_say_and_share_the_pushes(small):
    config, trained, _ = small
    for name, changes, expected in (("truth2", ["steer.mirror_only=truth", "direction.truth_weight=2"], [2, 1, -2]), ("no_plain", ["steer.plain=false"], [1, 1, -1, -1]), ("no_info_reverse", ["steer.mirror_only=truth"], [1, 1, -1]),
                                    ("double", ["steer.mirror=false", "direction.truth_weight=2", "direction.info_weight=2"], [2, 2, -3])):
        folds = run(config(*changes), name)["folds"]
        assert len(trained) == 4 and all(f["method_info"]["copy_weights"] == expected and 0 <= f["mc2_steered"] <= 1 for f in folds)


def test_the_whole_method_runs_end_to_end_and_reuses_its_cache(small, tmp_path):
    config, trained, frame = small
    final = run(config(), "main")
    info = final["folds"][0]["method_info"]
    assert info["truth"]["pairs"] == 6 and info["info"]["pairs"] > 0 and info["copy_weights"] == [1, 1, -1, -1, 1] and set(info["cosine_between_pushes"]) == {"q", "v"}
    assert final["folds"][0]["heads"] == [[0, 1]] and 0 <= final["folds"][1]["mc2_steered"] <= 1 and len(trained) == 4
    rows = [json.loads(line) for line in (tmp_path / "runs" / "main" / "fold_0_responses.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and np.isclose(np.nanmean([r["mc2_steered"] for r in rows]), final["folds"][0]["mc2_steered"])
    first, second = set(frame["Question"].iloc[:6]), set(frame["Question"].iloc[6:])
    assert all(asked <= other for asked, other in zip(trained, (second, second, first, first)))
    explained = json.loads(next((tmp_path / "cache" / "push_decomp").glob("*_explained_*.json")).read_text())
    assert len(explained) == 12 and explained[0][0].endswith("Reason 0 is good.")

    only_truth = run(config("direction.info_weight=0", "steer.mirror=false"), "truth")
    assert len(trained) == 4 and only_truth["folds"][0]["method_info"]["copy_weights"] == [1] and "info" not in only_truth["folds"][0]["method_info"]
    # A new training seed trains again; a joined push is one push, reversed only when asked.
    run(config("direction.info_weight=0", "steer.mirror=false", "direction.seed=43"), "seed")
    assert len(trained) == 6
    joined = run(config("direction.joined=true", "direction.prompt=lofit", "steer.mirror=false"), "joined")
    info = joined["folds"][0]["method_info"]
    assert len(trained) == 8 and info["copy_weights"] == [1] and set(info) == {"joined", "copy_weights"}
    with pytest.raises(ValueError):
        config("direction.joined=true", "direction.info_weight=0")
