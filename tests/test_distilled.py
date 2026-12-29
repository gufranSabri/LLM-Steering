from __future__ import annotations

import pytest
import torch

from src.common import scaled
from src.steer import distilled as D, student as S
from src.steer.mixture import copies, mixed, mixture
from tests.test_push_decomp import _load_lm, _pushes
from tests.test_student import _seqs


@pytest.fixture(scope="module")
def setup():
    lm = _load_lm()
    parts, weights = mixture(_pushes(lm), "output", True)
    seqs = _seqs(lm)
    return lm, parts, weights, seqs, D.Targets(lm.model.lm_head, S.record(lm, parts, seqs, 2, "t"), seqs, weights, parts.index(None))


def test_targets_are_the_five_copies_scores(setup):
    lm, parts, weights, seqs, targets = setup
    for i, (ids, start) in enumerate(seqs):
        with torch.no_grad(), mixed(lm.model, parts, weights, 0.1, False):
            expected = lm.model(torch.tensor([ids])).logits[0, start:].log_softmax(-1)
        assert torch.allclose(targets(i, "cpu"), expected, atol=1e-2)


def test_sharing_the_start_changes_neither_the_words_nor_the_gradient(setup):
    lm, parts, _, seqs, _ = setup
    one, out = S.added(parts), []
    for p in lm.model.parameters():
        p.requires_grad_(False)
    for shared in (True, False):
        pushes = {site: {h: v.clone().requires_grad_() for h, v in by_head.items()} for site, by_head in one.items()}
        with copies(lm.model, [pushes]):
            got = D.word_logps(lm, seqs, D._prefix(seqs)) if shared else torch.cat([lm.model(torch.tensor([ids])).logits[0, start:].log_softmax(-1) for ids, start in seqs])
        got[:, 7].sum().backward()
        out.append((got.detach(), torch.cat([v.grad for by_head in pushes.values() for v in by_head.values()])))
    assert len(D._prefix(seqs)) > 5 and out[0][1].abs().max() > 0
    assert torch.allclose(out[0][0], out[1][0], atol=1e-4) and torch.allclose(out[0][1], out[1][1], atol=1e-4, rtol=1e-2)


def test_training_finds_a_push_and_leaves_the_model_and_the_start_alone(setup):
    # The target is one known push, so it can be reached. The start is a tenth of it.
    lm, parts, _, seqs, _ = setup
    goal = scaled(S.added(parts), 5)
    targets = D.Targets(lm.model.lm_head, S.record(lm, [goal, None], seqs, 2, "t"), seqs, [1.0, 0.0], 1)
    start = scaled(goal, 0.1)
    before, weights = {s: {h: v.clone() for h, v in b.items()} for s, b in start.items()}, [p.clone() for p in lm.model.parameters()]
    pushes, history = D.fit(lm, start, [(seqs, targets)], (seqs, targets), D.Settings(epochs=60, lr=0.3, batch_size=3, micro_batch_size=2), 0, "t")
    assert D.distance(lm, goal, seqs, targets, 2)["kl"] < 1e-5
    assert min(x["kl"] for x in history) < 0.3 * history[0]["kl"], (history[0], history[-1])
    assert D.distance(lm, pushes, seqs, targets, 2)["kl"] == pytest.approx(min(x["kl"] for x in history), rel=1e-3)
    assert all(torch.equal(v, before[s][h]) for s, b in start.items() for h, v in b.items()) and all(torch.equal(a, b) for a, b in zip(weights, lm.model.parameters()))


def test_the_next_words_count_when_asked(setup):
    lm, parts, _, seqs, targets = setup
    left = [min(x["word"] for x in D.fit(lm, S.added(parts), [(seqs, targets)], (seqs, targets), D.Settings(epochs=20, lr=0.1, batch_size=3, word_weight=w), 0, "t")[1][1:]) for w in (0.0, 5.0)]
    assert left[1] < left[0]
