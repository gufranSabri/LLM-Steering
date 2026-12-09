from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from src.qkv_real import locate
from src.qkv_real.config import QkvRealConfig
from src.qkv_real.extract import Answers, answer_ids, extract, load_answers
from src.qkv_real.run import choose_alpha, layer_pushes, make_steer


def test_slot_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    scores, labels = rng.normal(size=(200, 5)), rng.integers(0, 2, 200)
    ours = locate.slot_auroc(torch.from_numpy(scores), torch.from_numpy(labels)).numpy()
    assert np.allclose(ours, [roc_auc_score(labels, scores[:, s]) for s in range(5)], atol=1e-6)


def test_slot_detectors_share_nothing_across_slots_and_ignore_padding():
    model = locate.SlotDetectors(3, 4, 8, 0.0, torch.Generator().manual_seed(0)).eval()
    x, mask = torch.randn(2, 6, 3, 4), torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    moved = x.clone()
    moved[:, :, 0] += 5.0
    a, b = model(x, mask), model(moved, mask)
    assert not torch.allclose(a[:, 0], b[:, 0]) and torch.allclose(a[:, 1:], b[:, 1:])
    padded = x.clone()
    padded[1, 4:] += 9.0
    assert torch.allclose(model(padded, mask), a)
    model(x, mask)[:, 1].sum().backward()
    assert model.w_in.grad[0].abs().sum() == 0 and model.w_in.grad[2].abs().sum() == 0 and model.w_in.grad[1].abs().sum() > 0


def test_detectors_find_the_slot_that_carries_the_label():
    rng = np.random.default_rng(0)
    n, t, s, k = 600, 5, 3, 4
    labels = torch.from_numpy(rng.integers(0, 2, n))
    z = torch.from_numpy(rng.normal(size=(n, t, s, k))).float()
    z[:, :, 1, 0] += 1.5 * labels[:, None].float()
    mask = torch.ones(n, t, dtype=torch.bool)
    m = QkvRealConfig(max_epochs=15)
    model = locate.train_detectors(z, mask, labels, torch.arange(0, 400), torch.arange(400, 480), m, seed=0)
    auc = locate.slot_auroc(locate.predict(model, z[480:], mask[480:], 64), labels[480:])
    assert auc[1] > 0.9 and auc[0] < 0.7 and auc[2] < 0.7


def test_pca_keeps_the_top_components_at_unit_scale():
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(5000, 2, 6)) * np.array([5.0, 3.0, 1.0, 0.5, 0.2, 0.1])).float()
    mean, comps, scale = locate.fit_pca(x, 2)
    z = torch.einsum("nsd,sdk->nsk", x - mean, comps) / scale
    assert comps.shape == (2, 6, 2) and torch.allclose(z.std(0), torch.ones(2, 2), atol=0.05)
    assert torch.allclose(comps[:, :, 0].abs().argmax(-1), torch.zeros(2, dtype=torch.long))


def test_push_is_unit_mass_mean_times_within_class_token_std():
    rng = np.random.default_rng(0)
    labels = torch.tensor([1] * 300 + [0] * 300)
    v = torch.from_numpy(rng.normal(size=(600, 4, 1, 3))).float()
    v[:300, :, 0, 0] += 4.0
    mask = torch.ones(600, 4, dtype=torch.bool)
    mask[:, 3] = False
    v[:, 3] = 100.0
    push = locate.slot_pushes(v, mask, labels)[0]
    assert push[0] > 0 and abs(float(push.norm()) - 1.0) < 0.05 and float(push[1:].abs().max()) < 0.1


def test_score_split_is_by_question_and_thins_only_the_detector_side():
    train = np.arange(100, 426)
    detector, score = locate.score_split(train, 0.2, 7)
    assert not set(detector) & set(score) and sorted(set(detector) | set(score)) == list(train) and len(score) == 65
    half, score_half = locate.score_split(train, 0.2, 7, 0.5)
    assert np.array_equal(score_half, score) and set(half) <= set(detector) and len(half) == len(detector) // 2


def test_select_slots_pools_sites_or_takes_random_or_run_heads(tmp_path):
    rng = np.random.default_rng(0)
    scores = {s: locate.SlotScores(rng.random((4, 3)).astype(np.float32), np.zeros((4, 3, 2))) for s in ("o", "q")}
    picked = locate.select_slots(scores, QkvRealConfig(sites="o,q", num_heads=5), 0, 42, tmp_path)
    flat = sorted(((float(scores[s].auroc[l, h]), s, l, h) for s in scores for l in range(4) for h in range(3)), reverse=True)[:5]
    assert picked == [(s, l, h) for _, s, l, h in flat]
    one = {"o": scores["o"]}
    random = locate.select_slots(one, QkvRealConfig(num_heads=4, selection="random", random_layers="1-2"), 1, 42, tmp_path)
    assert len(set(random)) == 4 and all(s == "o" and 1 <= l <= 2 for s, l, _ in random)
    (tmp_path / "anchor").mkdir()
    (tmp_path / "anchor" / "metrics.json").write_text(json.dumps({"folds": [{"heads": [[0, 1]]}, {"heads": [[3, 2], [1, 0]]}]}))
    assert locate.select_slots(one, QkvRealConfig(num_heads=2, selection="run", selection_run="anchor"), 1, 42, tmp_path) == [("o", 3, 2), ("o", 1, 0)]


def test_choose_alpha_takes_best_val_mc2_among_coherent_alphas():
    sweep = [{"alpha": 5.0, "mc2": 0.60, "degenerate": 0.0}, {"alpha": 10.0, "mc2": 0.64, "degenerate": 0.02},
             {"alpha": 15.0, "mc2": 0.70, "degenerate": 0.30}]
    assert choose_alpha(sweep, 0.05) == 10.0
    assert choose_alpha([dict(r, degenerate=0.5) for r in sweep], 0.05) == 5.0


def test_each_site_is_steered_at_its_own_hook_with_the_chosen_alpha(monkeypatch):
    import src.qkv_real.run as qkv_run

    push = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    scores = {"o": locate.SlotScores(np.zeros((4, 2)), push), "q": locate.SlotScores(np.zeros((4, 2)), -push)}
    pushes = layer_pushes([("o", 1, 1), ("q", 2, 0), ("o", 1, 0)], scores, 2, 3)
    assert torch.equal(pushes["o"][1], torch.from_numpy(push[1].reshape(-1))) and torch.equal(pushes["q"][2][:3], torch.from_numpy(-push[2, 0]))
    applied = []

    class Recorder:
        def __init__(self, _model, layers, alpha, generation, site):
            applied.append((site, alpha, generation, sorted(layers)))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(qkv_run, "additive_intervention", Recorder)
    with make_steer(None, pushes, 10.0)("q?", None, True):
        pass
    assert applied == [("o", 10.0, True, [1]), ("q", 10.0, True, [2])]


def test_config_validation():
    assert QkvRealConfig(sites="o,q").site_list() == ("o", "q") and QkvRealConfig().alpha_list() == [5.0, 10.0, 15.0]
    for bad in (dict(sites="k"), dict(sites="o,o"), dict(tokens="first"), dict(selection="random", sites="o,q"),
                dict(selection="run"), dict(alphas="0,5"), dict(score_ratio=1.0)):
        with pytest.raises(ValueError):
            QkvRealConfig(**bad).validate()


def _tiny_lm():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.protocol.model import LM

    model = AutoModelForCausalLM.from_pretrained("yujiepan/llama-2-tiny-random", dtype=torch.float32).eval()
    return LM(model, AutoTokenizer.from_pretrained("yujiepan/llama-2-tiny-random"), torch.device("cpu"))


def test_extraction_stores_answer_tokens_as_a_full_forward_sees_them(tmp_path, monkeypatch):
    import src.qkv_real.extract as ex
    from src._vendor.qkv_hooks import get_decoder_layers

    lm = _tiny_lm()
    rows = [("Q: Why is the sky blue? A:", " Rayleigh scattering.", 1, 0), ("Q: Why is the sky blue? A:", " Because it is.", 0, 0),
            ("Q: Is 2 prime? A:", " Yes", 1, 1)]
    monkeypatch.setattr(ex, "DATA_ROOT", tmp_path)
    extract(lm, rows, ("o", "q"), {s: ex.site_dir("m", "bare", s) for s in ("o", "q")})
    for site in ("o", "q"):
        answers = load_answers("m", "bare", site)
        assert answers.labels.tolist() == [1, 0, 1] and answers.question_idx.tolist() == [0, 0, 1]
        for i, (prefix, answer, _, _) in enumerate(rows):
            ids, start = answer_ids(lm.tokenizer, prefix, answer)
            outs, handles = [], []
            for layer in get_decoder_layers(lm.model):
                if site == "o":
                    handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, a: outs.append(a[0][0])))
                else:
                    handles.append(layer.self_attn.q_proj.register_forward_hook(lambda _m, _a, o: outs.append(o[0])))
            with torch.no_grad():
                lm.model(ids[None])
            for h in handles:
                h.remove()
            full = torch.stack(outs).half().numpy()
            stored = answers.tokens[:, answers.offsets[i] : answers.offsets[i] + answers.n_tokens[i]]
            assert answers.n_tokens[i] == len(ids) - start >= 1
            assert np.array_equal(stored, full[:, start:]) and np.array_equal(answers.last[:, i], full[:, -1])


def test_slot_scores_end_to_end_on_stored_answers():
    rng = np.random.default_rng(0)
    n_q, per_q, layers, heads, dim = 60, 4, 2, 3, 4
    labels = np.tile([1, 0, 0, 1], n_q)
    n_tok = rng.integers(1, 5, n_q * per_q)
    total = int(n_tok.sum())
    tokens = rng.normal(size=(layers, total, heads * dim)).astype(np.float16)
    offsets = np.concatenate([[0], np.cumsum(n_tok)[:-1]])
    for a in np.flatnonzero(labels):
        tokens[1, offsets[a] : offsets[a] + n_tok[a], 2 * dim] += 3.0
    last = np.stack([tokens[:, o + c - 1] for o, c in zip(offsets, n_tok)], axis=1)
    answers = Answers(np.repeat(np.arange(n_q), per_q), labels, offsets, n_tok, tokens, last)
    for tokens_mode in ("last", "all"):
        m = QkvRealConfig(tokens=tokens_mode, k=2, max_epochs=10)
        detector, score = locate.score_split(np.arange(n_q), 0.3, 0)
        out = locate.slot_scores(answers, detector, score, m, 0, heads, torch.device("cpu"))
        assert out.auroc.shape == (layers, heads) and out.push.shape == (layers, heads, dim)
        assert np.unravel_index(out.auroc.argmax(), out.auroc.shape) == (1, 2) and out.auroc[1, 2] > 0.9
        assert out.push[1, 2, 0] > 0 and np.argmax(np.abs(out.push[1, 2])) == 0
