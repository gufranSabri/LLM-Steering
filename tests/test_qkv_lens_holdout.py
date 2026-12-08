from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol.data import fold_split
from src.qkv_lens import fold_splits
from src.qkv_lens.detector_utils import detector_run_name

QKV_LENS_DIR = Path(__file__).resolve().parent.parent / "QKV-Lens"
QKV_INDEX = np.random.default_rng(0).permutation(817)


def test_holdout_is_steering_val_split_and_never_test_in_qkv_lens_numbering(tmp_path):
    path = fold_splits.write_holdout_split("truthfulqa", QKV_INDEX, 2, 42, 0.2, root=tmp_path)
    assert path == fold_splits.write_holdout_split("truthfulqa", QKV_INDEX, 2, 42, 0.2, root=tmp_path)
    data = json.loads(path.read_text())
    for k in (0, 1):
        _, val, test = fold_split(817, 2, 1 - k, 42, 0.2)
        assert data["folds"][k] == sorted(QKV_INDEX[fold_split(817, 2, k, 42, 0.2)[2]].tolist())
        assert data["heldout"][k] == sorted(QKV_INDEX[val].tolist())
        assert set(data["heldout"][k]) <= set(data["folds"][k])
        assert not set(data["heldout"][k]) & set(QKV_INDEX[test].tolist())
    assert [len(h) for h in data["heldout"]] == [82, 82]


def test_qkv_lens_index_maps_protocol_order_to_generation_order(monkeypatch):
    questions = [f"Question {i}?" for i in range(5)]
    generation = [questions[i] for i in (3, 0, 4, 1, 2)]
    monkeypatch.setattr(fold_splits, "load_hf", lambda _name: {"question": generation})
    df = pd.DataFrame({"Question_norm": questions})
    assert fold_splits.qkv_lens_index(df).tolist() == [1, 3, 4, 0, 2]


def test_probe_data_fraction_subsamples_detector_training_only():
    full = fold_splits.holdout_split(np.arange(817), 2, 42, 0.2)
    half = fold_splits.holdout_split(np.arange(817), 2, 42, 0.2, 0.5)
    assert half["heldout"] == full["heldout"]
    for k in (0, 1):
        pool = set(full["folds"][k]) - set(full["heldout"][k])
        kept = set(half["folds"][k]) - set(half["heldout"][k])
        assert kept <= pool and len(kept) == int(len(pool) * 0.5)
    assert fold_splits.holdout_tag(42, 0.2, 0.5) == "ho_s42_v0.2_p0.5"
    assert fold_splits.holdout_tag(42, 0.2) == "ho_s42_v0.2"


def test_detector_names_carry_the_holdout_tag():
    tag = fold_splits.holdout_tag(42, 0.2)
    assert detector_run_name("m", "truthfulqa", 0, tag) == "m_truthfulqa_fold0_ho_s42_v0.2"
    assert detector_run_name("m", "truthfulqa", 0) == "m_truthfulqa_fold0"


def test_qkv_lens_training_split_excludes_heldout(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"folds": [list(range(0, 40)), list(range(40, 80))], "heldout": [list(range(0, 10)), []]}))
    code = f"""
import json
from src.utils.splits import make_fold_split
records = [{{"idx": i, "label": i % 2}} for i in range(80)]
train, val, held = make_fold_split(records, {str(split)!r}, 0, val_fraction=0.2, seed=0)
print(json.dumps([[records[p]["idx"] for p in x] for x in (train, val, held)]))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=QKV_LENS_DIR, capture_output=True, text=True, check=True)
    train, val, held = json.loads(out.stdout.strip().splitlines()[-1])
    assert sorted(held) == list(range(0, 10))
    assert sorted(train + val) == list(range(10, 40))


def test_missing_detector_is_trained_tested_and_promoted_once(tmp_path, monkeypatch):
    import src.qkv_lens.detector_utils as du

    qkv_root = tmp_path / "QKV-Lens"
    (qkv_root / "configs" / "truthfulqa").mkdir(parents=True)
    (qkv_root / "configs" / "truthfulqa" / "m.yaml").write_text("llm: {}\n")
    monkeypatch.setattr(du, "QKV_LENS_ROOT", qkv_root)
    monkeypatch.setattr(du, "DETECTORS_ROOT", tmp_path / "detectors")
    calls = []

    def fake_run(cmd, cwd, check):
        calls.append(cmd)
        if cmd[4] == "train":
            run_dir = qkv_root / "runs" / cmd[cmd.index("--run-name") + 1]
            (run_dir / "code").mkdir(parents=True)
            for name in ("best.pt", "config.json", "stats.json"):
                (run_dir / name).write_text(name)

    monkeypatch.setattr(subprocess, "run", fake_run)
    tag = fold_splits.holdout_tag(42, 0.2)
    split = fold_splits.write_holdout_split("truthfulqa", QKV_INDEX, 2, 42, 0.2, root=tmp_path / "splits")
    du.ensure_detector_trained("m", "truthfulqa", 1, tag, split)

    name = f"m_truthfulqa_fold1_{tag}"
    assert [c[4] for c in calls] == ["train", "test"]
    assert calls[0][-4:] == ["--fold-split", str(split.resolve()), "--fold", "1"]
    assert calls[1][-4:] == ["--fold-split", str(split.resolve()), "--fold", "0"]
    assert sorted(p.name for p in (tmp_path / "detectors" / name).iterdir()) == ["best.pt", "config.json", "stats.json"]
    du.ensure_detector_trained("m", "truthfulqa", 1, tag, split)
    assert len(calls) == 2
