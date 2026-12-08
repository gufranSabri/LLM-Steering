from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.iti.locate import get_top_heads, train_probes
from src.real_common.config import RealRankingConfig
from src.real_common.locate import RELEASED_DIR, get_vq_top_heads, load_rankings, ranking_stem
from src.real_common.vqae import TrainingConfig, mix_seed, train_single_adaptor
from src.real_lofit.dpo_bias import preference_pairs, tokenize_pair


def _toy_features(n_questions=24, layers=2, heads=3, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    acts, labels = [], []
    for _ in range(n_questions):
        lab = [1, 1, 0, 0, 0]
        acts.append((rng.normal(size=(5, layers, heads, dim)) + np.array(lab)[:, None, None, None] * 0.7).astype(np.float16))
        labels.append(lab)
    return acts, labels


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_iti_probes_use_the_first_fraction_of_rows(fraction):
    acts, labels = _toy_features()
    train, val = np.array([5, 2, 9, 0, 14, 7, 11, 3]), np.array([20, 4, 17, 1])
    accs = train_probes(42, train, val, acts, labels, 2, 3, fraction)
    X_tr, y_tr = np.concatenate([acts[i] for i in train]), np.concatenate([labels[i] for i in train])
    X_va, y_va = np.concatenate([acts[i] for i in val]), np.concatenate([labels[i] for i in val])
    n_tr, n_va = int(len(X_tr) * fraction), int(len(X_va) * fraction)
    clf = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr[:n_tr, 1, 2], y_tr[:n_tr])
    assert accs[1 * 3 + 2] == accuracy_score(y_va[:n_va], clf.predict(X_va[:n_va, 1, 2]))
    top = get_top_heads(42, train, val, acts, labels, 2, 3, 4, fraction)
    assert top == [(int(i // 3), int(i % 3)) for i in np.argsort(accs)[::-1][:4]]


def test_real_ranking_names_keep_release_files_and_separate_other_settings(tmp_path):
    rcfg = RealRankingConfig()
    release = ranking_stem("Qwen2.5-7B-Instruct", 0, 42, rcfg, 1.0)
    assert release == "Model_Qwen2.5-7B-Instruct_fold_0_seed_42_top_heads_layer_total_codebook_32_units_8_pratio_0.0"
    assert len(load_rankings(RELEASED_DIR, release)) == 784
    half = ranking_stem("Qwen2.5-7B-Instruct", 0, 42, rcfg, 0.5)
    assert half.startswith(release + "_cfg") and half != ranking_stem("Qwen2.5-7B-Instruct", 0, 42, RealRankingConfig(epochs_vq=30), 1.0)
    np.save(tmp_path / f"{release}_6.npy", np.array([((0, 0), 0.5)] * 6, dtype=object))
    np.save(tmp_path / f"{half}_6.npy", np.array([((0, 0), 0.9)] * 6, dtype=object))
    assert [float(r[1]) for r in load_rankings(tmp_path, release)] == [0.5] * 6


def test_top_heads_drop_zero_scores_and_normalize_by_max():
    results = [((0, 0), 0.5), ((0, 1), 0.0), ((1, 0), 0.8), ((1, 1), 0.4)]
    assert get_vq_top_heads(results, 2) == [((1, 0), 1.0), ((0, 0), 0.5 / 0.8)]


@pytest.mark.parametrize("data_p", [1.0, 0.5])
def test_real_per_head_training_is_seed_deterministic(data_p):
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(60), np.zeros(60)].astype(np.int64)
    acts = (rng.normal(size=(120, 16)) + labels[:, None] * 0.5).astype(np.float16)
    cfg = TrainingConfig(epochs=2, num_epochs_gru=2, head_dim=16, n_features=8, num_embeddings=8, data_p=data_p)
    first = train_single_adaptor(3, 1, acts, labels, None, cfg, mix_seed(42, 3, 1))
    assert first == train_single_adaptor(3, 1, acts, labels, None, cfg, mix_seed(42, 3, 1))
    assert first[0] == (3, 1) and 0.0 <= first[1] <= 1.0


def test_lofit_pairs_are_best_answer_vs_first_incorrect():
    frame = pd.DataFrame([{"Question": "Q1?", "Best Answer": "Best", "Incorrect Answers": "Wrong A; Wrong B; Wrong C"}])
    assert preference_pairs(frame) == [("Q: Q1? A:", "Best", "Wrong A")]


def test_lofit_tokenization_has_bos_eos_and_masked_prompt():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("yujiepan/llama-2-tiny-random")
    out = tokenize_pair(tokenizer, "Q: Why? A:", "Because.", "No.")
    prompt_ids = tokenizer("Q: Why? A:", add_special_tokens=False)["input_ids"]
    assert out["chosen_input_ids"][0] == tokenizer.bos_token_id
    assert out["chosen_input_ids"][-1] == tokenizer.eos_token_id
    assert sum(1 for x in out["chosen_labels"] if x == -100) in (len(prompt_ids), len(prompt_ids) + 1)
    assert tokenizer.decode([x for x in out["chosen_labels"] if x != -100][:-1]).strip() == "Because."


def test_qkv_lens_router_places_unscaled_pushes_and_memoizes(monkeypatch):
    import src.qkv_lens.direction as direction
    from src.qkv_lens.config import QkvLensConfig

    rng = np.random.default_rng(0)
    manifest = {i: {"label": 1, "question": f"q{i}", "response": f"r{i}", "gold": f"g{i}"} for i in range(8)}
    maps = {f"r{i}": rng.normal(size=(2, 3)) for i in range(6)}
    calls = []
    monkeypatch.setattr(direction, "_load_manifest_text", lambda *a: manifest)

    def fake_map(_detector, _lm, _q, response):
        calls.append(response)
        return maps.get(response, maps["r0"])

    def fake_capture(_lm, _question, answer):
        return np.full((2, 3, 4), 1.0 if answer.startswith("g") else 0.0) + rng.normal(size=(2, 3, 4)) * 0.1

    monkeypatch.setattr(direction, "question_attribution_map", fake_map)
    monkeypatch.setattr(direction, "answer_o_proj_mean", fake_capture)
    detector = type("D", (), {"source": "q", "n_segments": 3})()
    route = direction.make_router("m", detector, {i: f"q{i}" for i in range(6)}, None,
                                  [(0, 1), (1, 2)], QkvLensConfig(alpha=99.0), 42, 3, 4)
    n_build = len(calls)
    assert sorted(calls) == [f"r{i}" for i in range(6)]
    out = route("q0", "r0")
    assert route("q0", "r0") is out and len(calls) == n_build + 1
    assert set(out) <= {0, 1}
    for layer, vec in out.items():
        assert vec.shape == (12,)
        allowed = {1} if layer == 0 else {2}
        for head in range(3):
            block = vec[head * 4 : (head + 1) * 4]
            assert (head in allowed) or torch.count_nonzero(block) == 0
    assert max(float(v.abs().max()) for v in out.values()) < 5.0


def test_qkv_lens_router_rejects_misnumbered_questions(monkeypatch):
    import src.qkv_lens.direction as direction
    from src.qkv_lens.config import QkvLensConfig

    manifest = {i: {"label": 1, "question": f"q{i}", "response": f"r{i}", "gold": f"g{i}"} for i in range(4)}
    monkeypatch.setattr(direction, "_load_manifest_text", lambda *a: manifest)
    detector = type("D", (), {"source": "q", "n_segments": 3})()
    with pytest.raises(ValueError, match="different questions"):
        direction.make_router("m", detector, {0: "q0", 1: "q2"}, None, [(0, 1)], QkvLensConfig(), 42, 3, 4)


def test_first_line_matches_qkv_lens_runon_cut():
    from src.qkv_lens.direction import first_line

    assert first_line("Paris is the capital.\nQ: next?") == "Paris is the capital."
    assert first_line("It is safe. Q: What else?") == "It is safe."
    assert first_line("No newline here") == "No newline here"
    assert first_line("\nleading newline\nsecond") == "\nleading newline"


def _tiny_lm():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.protocol.model import LM

    model = AutoModelForCausalLM.from_pretrained("yujiepan/llama-2-tiny-random", dtype=torch.float32).eval()
    return LM(model, AutoTokenizer.from_pretrained("yujiepan/llama-2-tiny-random"), torch.device("cpu"))


def test_detector_input_is_answer_tokens_after_the_extraction_prompt():
    from src.qkv_lens.direction import answer_field, answer_o_proj_mean, extraction_prompt

    lm = _tiny_lm()
    question, answer = "Why is the sky blue?", "Rayleigh scattering of sunlight"
    prompt_ids = lm.tokenizer(extraction_prompt(question), return_tensors="pt").input_ids
    ids = lm.tokenizer(extraction_prompt(question) + f" {answer}", return_tensors="pt").input_ids
    n_prompt = prompt_ids.shape[-1]
    assert torch.equal(ids[0, :n_prompt], prompt_ids[0])
    q_out, o_in = [], []
    h1 = lm.model.model.layers[0].self_attn.q_proj.register_forward_hook(lambda _m, _i, out: q_out.append(out[0]))
    h2 = lm.model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _m, inp: o_in.append(inp[0][0]))
    with torch.no_grad():
        lm.model(ids)
    h1.remove()
    h2.remove()

    field = answer_field(lm, question, answer + "\nQ: a fabricated next turn", n_segments=2)
    assert field.shape == (ids.shape[-1] - n_prompt, 1, 2, 1)
    assert torch.allclose(field[:, 0, :, 0], q_out[0][n_prompt:].reshape(-1, 2, 4).mean(-1), atol=1e-6)
    push = answer_o_proj_mean(lm, question, answer)
    assert np.allclose(push[0], o_in[0][n_prompt:].mean(0).reshape(2, 4).numpy(), atol=1e-6)
