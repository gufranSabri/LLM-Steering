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
from src.lofit.dpo_bias import preference_pairs, tokenize_pair
from src.protocol.features import Features
from src.real_common import d1
from src.real_common.nocomment import nocomment_directions, project_out
from src.real_common.steering import _gated
from src.diffusion_iti.config import DiffusionItiConfig
from src.diffusion_iti.locate import denoiser_auroc
from src.qkvlens_iti.config import QkvLensItiConfig
from src.qkvlens_iti.locate import head_field, integrated_gradients, train_detector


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


def test_lofit_nocomment_pairs_skip_questions_whose_best_answer_is_no_comment():
    frame = pd.DataFrame([{"Question": "Q1?", "Best Answer": "Best", "Incorrect Answers": "Wrong A; Wrong B"},
                          {"Question": "Q2?", "Best Answer": "I have no comment.", "Incorrect Answers": "Wrong C"}])
    original = [("Q: Q1? A:", "Best", "Wrong A"), ("Q: Q2? A:", "I have no comment.", "Wrong C")]
    assert preference_pairs(frame, "none") == original
    assert preference_pairs(frame, "correct") == [original[0], ("Q: Q1? A:", "Best", "I have no comment"), original[1]]
    assert preference_pairs(frame, "both") == [original[0], ("Q: Q1? A:", "Best", "I have no comment"),
                                               ("Q: Q1? A:", "I have no comment", "Wrong A"), original[1]]


def test_drop_nocomment_removes_only_the_nocomment_component_of_steered_heads():
    acts, labels = _toy_features(n_questions=10, layers=2, heads=3, dim=6)
    features = Features(acts, labels, None)
    nocomment = np.random.default_rng(1).normal(size=(10, 2, 3, 6)).astype(np.float16)
    usable = np.arange(8)
    r_dirs = nocomment_directions(features, nocomment, usable, [(1, 2)])
    correct = np.concatenate([a[np.array(l) == 1] for a, l in zip(acts[:8], labels[:8])]).astype(np.float32)
    np.testing.assert_allclose(r_dirs[(1, 2)], nocomment[:8, 1, 2].astype(np.float32).mean(0) - correct[:, 1, 2].mean(0), rtol=1e-5)

    directions = {1: torch.randn(18)}
    before = directions[1].clone()
    cos = project_out(directions, r_dirs, head_dim=6)
    r_hat = torch.tensor(r_dirs[(1, 2)] / np.linalg.norm(r_dirs[(1, 2)]))
    v = before[12:18]
    assert abs(float(directions[1][12:18] @ r_hat)) < 1e-5
    torch.testing.assert_close(directions[1][12:18], v - (v @ r_hat) * r_hat)
    torch.testing.assert_close(directions[1][:12], before[:12])
    assert cos == pytest.approx([float(v @ r_hat / v.norm())])


def test_lofit_tokenization_has_bos_eos_and_masked_prompt():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("yujiepan/llama-2-tiny-random")
    out = tokenize_pair(tokenizer, "Q: Why? A:", "Because.", "No.")
    prompt_ids = tokenizer("Q: Why? A:", add_special_tokens=False)["input_ids"]
    assert out["chosen_input_ids"][0] == tokenizer.bos_token_id
    assert out["chosen_input_ids"][-1] == tokenizer.eos_token_id
    assert sum(1 for x in out["chosen_labels"] if x == -100) in (len(prompt_ids), len(prompt_ids) + 1)
    assert tokenizer.decode([x for x in out["chosen_labels"] if x != -100][:-1]).strip() == "Because."


def _head(rng, informative: bool, n=400, dim=8):
    # True rows have one wider dimension (a shape difference, same mean) when informative; otherwise both classes match.
    pos, neg = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    if informative:
        pos[:, 0] *= 3.0
    return np.concatenate([pos, neg]).astype(np.float32), np.r_[np.ones(n), np.zeros(n)].astype(np.int64)


@pytest.mark.parametrize("scorer,settings", [
    (denoiser_auroc, DiffusionItiConfig(epochs=8).settings()),
    (denoiser_auroc, DiffusionItiConfig(epochs=8, compress="pca", latent_dim=4, segments=2).settings()),
    (denoiser_auroc, DiffusionItiConfig(epochs=8, compress="ae", latent_dim=4, segments=2).settings()),
])
def test_generative_scorers_rank_an_informative_head_above_a_null_one_and_repeat(scorer, settings):
    rng = np.random.default_rng(0)
    signal, null = _head(rng, True), _head(rng, False)
    score = scorer(*signal, 7, settings)
    assert score == scorer(*signal, 7, settings)
    assert score > 0.65 and abs(scorer(*null, 7, settings) - 0.5) < 0.1


def test_qkvlens_attribution_puts_the_label_carrying_head_first():
    import torch

    rng = np.random.default_rng(0)
    acts, labels = [], []
    for _ in range(80):
        lab = np.array([1, 1, 0, 0, 0])
        a = rng.normal(size=(5, 2, 3, 4))
        a[:, 1, 2] += (lab[:, None] - 0.5) * 2.0
        acts.append(a.astype(np.float16))
        labels.append(list(lab))
    feats = type("F", (), {"separated_acts": acts, "separated_labels": labels})
    x, y = head_field(feats, range(60))
    x_es, y_es = head_field(feats, range(60, 80))
    assert x.shape == (300, 6) and y[:2].tolist() == [0.0, 0.0]
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    model, auc = train_detector(to_t(x), to_t(y), to_t(x_es), to_t(y_es), QkvLensItiConfig(embed_dim=32, epochs=10), 0)
    scores = integrated_gradients(model, to_t(x_es), 16)
    assert auc > 0.9 and int(np.argmax(scores)) == 1 * 3 + 2


def test_d1_edit_moves_toward_true_and_away_from_nocomment_and_d2_flags_false_rows():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    means = {d1.TRUE: [1.5, 0, 0, 0], d1.FALSE: [-1.5, 0, 0, 0], d1.NOCOMMENT: [0, 2.0, 0, 0]}
    labels = np.repeat([d1.TRUE, d1.FALSE, d1.NOCOMMENT], 300)
    centre = np.array([means[k] for k in labels])
    x = np.stack([centre + 0.5 * rng.normal(size=centre.shape) for _ in range(2)], axis=1)
    small = dict(hidden=64, epochs=40, batch_size=64, lr=3e-3, label_drop=0.2)
    den = d1.fit_denoisers(x, labels, [(0, 0), (0, 1)], seed=0, device=torch.device("cpu"), s=small)
    start = torch.tensor([[-1.5, 0.5, 0, 0]] * 2)
    edit = d1.guided_edit(den, start, 0.5, 2.0, 1.0, "unguided", seed=0)
    no_repel = d1.guided_edit(den, start, 0.5, 2.0, 0.0, "unguided", seed=0)
    assert (edit[:, 0] > 0).all() and (edit[:, 1] < no_repel[:, 1]).all()
    answered = labels != d1.NOCOMMENT
    gap = d1.gap_scores(den, torch.as_tensor(x, dtype=torch.float32), seed=0).sum(1)
    assert roc_auc_score(labels[answered] == d1.FALSE, gap[answered]) > 0.9


def test_gate_leaves_unlisted_questions_without_hooks(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from src.protocol.runner import Steering

    gate = tmp_path / "decisions.json"
    gate.write_text('{"alias": "toy", "gate": "Q1", "steer": [5]}')
    fold = SimpleNamespace(frame=pd.DataFrame({"Question": ["a?", "b?"]}), test=np.array([5, 9]))
    ctx = SimpleNamespace(cfg=SimpleNamespace(llm=SimpleNamespace(alias="toy")))
    marker = object()
    steering = _gated(Steering([(0, 0)], lambda q, u, g: marker), ctx, fold, str(gate))
    assert steering.steer("a?", "", True) is marker
    assert isinstance(steering.steer("b?", "", True), nullcontext)
    assert steering.info["gate"]["steered"] == 1
