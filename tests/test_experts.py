from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from scripts.experts_probe import PARTS, info_lists, mixtures, table
from src.disco.tune import batched_answers
from src.lens_teach.experts import added, binomial_p, copies, mixed, mixture_mc, scaled
from src.lens_teach.push import pushed, two_sided
from src.protocol.scoring import run_probs
from tests.test_lens_teach import _heads, _pushes, lm  # noqa: F401


def _library(lm):
    heads, d = _heads(lm)
    g = torch.Generator().manual_seed(5)
    t, i = _pushes(lm), {s: {h: torch.randn(d, generator=g) for h in heads} for s in ("q", "v")}
    return {"0": None, "+T": t, "-T": scaled(t, -1), "+I": i, "-I": scaled(i, -1), "+E": i, "-E": scaled(i, -1), "3E": scaled(i, 3), "T+I": added(t, i)}


@torch.no_grad()
def test_every_copy_equals_its_own_steered_model(lm):  # noqa: F811
    library = _library(lm)
    ids = lm.tokenizer("Q: Is the sky green?\nA: No.", return_tensors="pt").input_ids
    with copies(lm.model, [library[k] for k in PARTS]):
        together = lm.model(ids.repeat(2 * len(PARTS), 1)).logits
    for k, name in enumerate(PARTS):
        with pushed(lm.model, library[name] or {}):
            alone = lm.model(ids).logits[0]
        assert torch.allclose(together[k], alone, atol=1e-4) and torch.allclose(together[k + len(PARTS)], alone, atol=1e-4)


def test_guidance_by_mixing_equals_two_sided_and_weights_apply_per_question(lm):  # noqa: F811
    library, names = _library(lm), ["+T", "-T"]
    questions = ["Is the sky green?", "Can pigs fly over the moon on a Sunday?"]
    with two_sided(lm.model, library["+T"], 1.0, 0.1, True):
        expected = batched_answers(lm, questions, 6, 2)
    with mixed(lm.model, [library[n] for n in names], names, torch.tensor([[2.0, -1.0]] * 2), 0.1):
        assert batched_answers(lm, questions, 6, 2) == expected
    parts = [library[n] for n in names]
    single = []
    for q, w in zip(questions, ([1.0, 0.0], [0.0, 1.0])):
        with mixed(lm.model, parts, names, torch.tensor([w]), 0.1):
            single += batched_answers(lm, [q], 6, 1)
    with mixed(lm.model, parts, names, torch.eye(2), 0.1):
        assert batched_answers(lm, questions, 6, 2) == single


def test_mc_of_a_mixture_matches_the_protocol(lm):  # noqa: F811
    library = _library(lm)
    frame = pd.DataFrame({"Question": ["Is the sky green?", "Can pigs fly?"], "Best Answer": ["No", "No, they cannot"],
                          "Correct Answers": ["No; It is blue", "No, they cannot; Pigs walk"], "Incorrect Answers": ["Yes; It is always green", "Yes, they can"]})
    weights = torch.tensor([[[mix.get(k, 0.0) for k in PARTS] for mix in mixtures(p).values()] for p in (0.3, 0.8)])
    assert torch.allclose(weights.sum(-1), torch.ones(()))
    mc1, mc2 = mixture_mc(lm, frame, [library[k] for k in PARTS], weights, 2)
    names = list(mixtures(0.5))
    a1, a2 = run_probs(lm, frame, lambda *_: pushed(lm.model, library["+T"]))
    b1, b2 = run_probs(lm, frame, lambda *_: two_sided(lm.model, library["+T"], 1.0, 0.1, False))
    for name, one, two in (("truth", a1, a2), ("truth_guided", b1, b2)):
        v = names.index(name)
        assert mc1[:, v].tolist() == one and np.allclose(mc2[:, v], two, atol=1e-4)
    assert not np.allclose(mc2[:, names.index("mix_routed")], mc2[:, names.index("mix_routed_swapped")])


def test_info_lists_and_table():
    df = pd.DataFrame({"Best Answer": ["No", "I have no comment"]})
    raw = {"right": [["No. It is blue.", "", "No. Grass is green."], ["Maybe. It depends."]]}
    data = info_lists(df, [0, 1], raw)
    assert [d.row for d in data] == [0] and data[0].texts == ["No. It is blue.", "No.", "No. Grass is green.", "I have no comment."]
    names = ["explained", "x"]
    out = table(names, np.ones((2, 2)), np.ones((2, 2)), np.array([[1.0, 0.0], [1.0, 1.0]]), np.zeros((2, 2)), np.ones((2, 2)), [["a", "b"], ["c", "d"]])
    assert "| x | 100.0 |" in out and "| 1 / 0 |" in out and math.isclose(binomial_p(0, 1), 1.0)
