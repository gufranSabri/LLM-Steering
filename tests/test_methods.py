from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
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
