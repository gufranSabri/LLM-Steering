from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import src.direction.disco
import src.direction.lofit
import src.direction.push_decomp as push_decomp
import src.locate.disco
import src.locate.real as real
import src.protocol.model as model_module
import src.tune as tune_module
from src.config import DIRECTION, LOCATE, STEER, load_config
from src.locate.disco import SiteStats
from src.pipeline import build, check_value_heads, prepare
from src.protocol.data import Fold
from src.protocol.features import Features
from src.protocol.model import LM, Geometry

MODEL_NAME = "yujiepan/llama-2-tiny-random"
METHODS = ("iti", "real_iti", "real_lofit", "disco", "push_decomp", "parity_steering")
FIXED = ["locate.num_heads=2", "tune=null", "protocol.max_new_tokens=3"]


def _load_lm(*_args) -> LM:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL_NAME, num_hidden_layers=2, initializer_range=0.5), dtype=torch.float32, attn_implementation="sdpa").eval()
    return LM(model, tokenizer, torch.device("cpu"))


@pytest.fixture(scope="module")
def lm() -> LM:
    return _load_lm()


@pytest.fixture
def context(tmp_path, monkeypatch):
    rng, n = np.random.default_rng(0), 10
    df = pd.read_csv("src/protocol/data/TruthfulQA.csv").iloc[:n].reset_index(drop=True)
    folds = [Fold(0, np.array([4, 5, 6]), np.array([7, 8, 9]), np.arange(4), df.iloc[:4])]
    labels = [[1, 1, 0, 0]] * n
    acts = [(rng.normal(size=(4, 2, 2, 4)) + np.array(l)[:, None, None, None]).astype(np.float16) for l in labels]
    features = Features(acts, labels, np.concatenate(acts))
    stats = {site: SiteStats(rng.normal(size=(2, 2, 4)).astype(np.float32), rng.uniform(0.5, 1, size=(2, 2))) for site in "qv"}
    for module in (src.locate.disco, src.direction.disco):
        monkeypatch.setattr(module, "fold_stats", lambda _ctx: [stats])
    monkeypatch.setattr(real, "head_scores", lambda *_: [((l, h), 0.9 - 0.1 * (l + 2 * h)) for l in range(2) for h in range(2)])
    monkeypatch.setattr(model_module, "load_lm", _load_lm)
    monkeypatch.setattr(src.direction.lofit, "load_questions", lambda path: df.iloc[:4] if "test" in Path(path).name else df.iloc[4:])
    monkeypatch.setattr(push_decomp, "truth_pairs", lambda _fold, _prompt: [[("a?", "No.", "Yes.")], [("b?", "Never.", "Always.")]])
    monkeypatch.setattr(push_decomp, "explained_answers", lambda *_: [[f"{b}. It is known."] * 2 for b in df["Best Answer"]])
    return lambda cfg: SimpleNamespace(cfg=cfg, df=df, folds=folds, geom=Geometry(2, 2, 4, 2), cache_root=tmp_path, out_dir=tmp_path, features=lambda: features)


@torch.no_grad()
def _logits(lm, steer, generation: bool) -> torch.Tensor:
    ids = lm.tokenizer("Q: one two three\nA:", return_tensors="pt").input_ids
    with steer("q", "u", generation):
        if generation:
            return lm.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=3, min_new_tokens=3, output_scores=True,
                                     return_dict_in_generate=True, pad_token_id=0).scores[-1]
        return lm.model(ids).logits.log_softmax(-1)


@pytest.mark.parametrize("direction", DIRECTION)
@pytest.mark.parametrize("locate", LOCATE)
def test_every_pick_of_the_three_stages_works_together(lm, context, locate, direction):
    unsteered = STEER["every_token"].steer(lm, [({}, 1.0)], STEER["every_token"].Settings())[0]
    plain = _logits(lm, unsteered, False)
    for steer in STEER:
        cfg = load_config("configs/push_decomp.yaml", FIXED + [f"locate.method={locate}", f"direction.method={direction}", f"steer.method={steer}", "steer.alpha=5"] + ["steer.width=16", "steer.epochs=2", "steer.new_questions=0"] * (steer == "student"))
        assert (cfg.method.locate.method, cfg.method.direction.method, cfg.method.steer.method) == (locate, direction, steer)
        ctx = context(cfg)
        state, = prepare(ctx)
        for pushes, _ in state.parts:
            assert set(pushes) == ({"o"} if direction in ("iti", "lofit") else {"q", "v"})
            assert all(len(by_head) == 2 and set(by_head) <= set(state.heads) for by_head in pushes.values())
        steering = build(ctx, ctx.folds[0], state, lm)
        steered = _logits(lm, steering.steer, False)
        assert steered.shape == plain.shape and torch.isfinite(steered).all() and not torch.allclose(steered, plain, atol=1e-3)
        assert torch.isfinite(_logits(lm, steering.steer, True)).any()
    assert torch.equal(_logits(lm, unsteered, False), plain)


def test_tuning_works_for_any_averaged_direction_and_keeps_its_answers_apart(context, monkeypatch):
    monkeypatch.setattr(tune_module, "judge_true_info", lambda questions, answers, *_: ([[1, len(a) % 2] for a in answers], 0))
    monkeypatch.setattr("src.protocol.judge.release_judge", lambda *_: None)
    paths = set()
    for config, sets in (("iti", ["tune.alphas.o=[5, 15]", "locate.num_heads=null", "steer.alpha=1"]), ("real_iti", ["tune.alphas.o=[5, 15]", "locate.num_heads=null", "steer.alpha=1"]), ("disco", [])):
        ctx = context(load_config(f"configs/{config}.yaml", sets + ["tune.head_fractions=[0.5, 1.0]", "protocol.max_new_tokens=2"]))
        state, = prepare(ctx)
        assert set(state.info) >= {"validation", "validation_unsteered"} and len(state.heads) in (2, 3, 4)
        paths.add(tune_module._cache_path(ctx, ctx.folds[0]))
    assert len(paths) == 3 and all(p.exists() for p in paths)
    with pytest.raises(ValueError, match="missing"):
        prepare(context(load_config("configs/disco.yaml", ["direction.method=iti"])))


def test_every_yaml_picks_its_own_parts():
    picks = {m: load_config(f"configs/{m}.yaml").method for m in METHODS}
    assert {m: (c.locate.method, c.direction.method, c.steer.method, c.tune is not None) for m, c in picks.items()} == {
        "iti": ("iti", "iti", "new_tokens", False), "real_iti": ("real", "iti", "new_tokens", False), "real_lofit": ("real", "lofit", "every_token", False),
        "disco": ("disco", "disco", "every_token", True), "push_decomp": ("real", "push_decomp", "mixture", False), "parity_steering": ("real", "push_decomp", "student", False)}
    assert [picks[m].locate.num_heads for m in METHODS] == [48, 48, 32, None, 32, 32] and picks["iti"].steer.alpha == picks["real_iti"].steer.alpha == 15.0
    assert sorted(p.stem for p in Path("configs").glob("*.yaml")) == sorted([*METHODS, "default"]) and all(Path(f"scripts/methods/{m}.sh").exists() for m in METHODS)


def test_set_picks_the_model_and_switches_methods():
    cfg = load_config("configs/real_lofit.yaml", ["model=llama2_7b", "locate.method=iti", "direction.lr=1e-3", "protocol.seed=43"])
    assert (cfg.llm.alias, cfg.llm.name, cfg.llm.released_heads) == ("llama2_7b", "meta-llama/Llama-2-7b-hf", "llama2_7B")
    assert (cfg.method.locate.num_heads, cfg.method.direction.lr, cfg.protocol.seed, cfg.method_name) == (32, 0.001, 43, "real_lofit")
    for bad in ("model=gpt", "model=[a]", "locate.method=lofit", "locate.codebok=3", "locate.num_heads=2.5", "steer.alpha=true", "nope.x=1", "steer.alpha"):
        with pytest.raises(ValueError):
            load_config("configs/real_lofit.yaml", [bad])
    with pytest.raises(ValueError, match="codebook"):
        load_config("configs/real_lofit.yaml", ["locate.method=iti", "locate.codebook=16"])


def test_shared_value_heads_allow_only_picks_that_number_heads_the_same_way():
    shared = Geometry(2, 4, 4, 2)
    for config, sets, ok in (("disco", [], True), ("push_decomp", [], True), ("iti", [], True), ("real_lofit", ["steer.method=mixture"], True), ("push_decomp", ["locate.method=disco"], False),
                             ("push_decomp", ["steer.method=every_token"], False), ("disco", ["steer.method=mixture"], False), ("real_lofit", ["direction.method=disco"], False)):
        method = load_config(f"configs/{config}.yaml", sets).method
        check_value_heads(method, Geometry(2, 4, 4, 4))
        if ok:
            check_value_heads(method, shared)
        else:
            with pytest.raises(ValueError, match="shared value heads"):
                check_value_heads(method, shared)
