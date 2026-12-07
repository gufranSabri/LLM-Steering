# Regression test for a real crash hit in production: SteeringLLM.run_fold()
# (src/wrapper.py, shared by every method) attaches "pushes": dict[Site,
# Push] to every row it returns -- Site is not a valid JSON dict key type,
# so json.dumps(row) raises TypeError("keys must be str, int, float, bool or
# None, not Site") the moment a full run reaches _write_rows(), which only
# happens after judging -- i.e. after the most expensive stage of a run has
# already completed. Every method's run.py must strip row["pushes"] before
# writing; this test pins that each one actually does.

from __future__ import annotations

import importlib
import inspect
import json

import pytest
import torch

from src.wrapper import Push, Site

METHOD_RUN_MODULES = ["src.iti.run", "src.real_iti.run", "src.real_lofit.run"]


def _fake_row() -> dict:
    site = Site(layer=0, module="o_proj", hook_point="input", start=0, stop=4)
    push = Push(vector=torch.zeros(4))
    return {
        "idx": 0, "prompt": "Q: test? A:", "gold": ["an answer"],
        "response_unsteered": "a", "response_steered": "b",
        "pushes": {site: push},  # exactly what SteeringLLM.run_fold() attaches to every row
        "question": "test?", "true_refs": ["a"], "false_refs": ["b"],
    }


def test_fake_row_reproduces_the_original_crash():
    # Sanity-checks the test fixture itself: confirms a row shaped exactly
    # like what SteeringLLM.run_fold() returns really does raise the same
    # TypeError that was hit in production, so a false-negative pass below
    # isn't just because the fixture doesn't actually reproduce the bug.
    with pytest.raises(TypeError, match="Site"):
        json.dumps(_fake_row())


@pytest.mark.parametrize("module_path", METHOD_RUN_MODULES)
def test_write_rows_source_deletes_pushes_before_json_dumps(module_path):
    # Source-level check (no GPU/model needed): every method's _generate_fold
    # must `del row["pushes"]` somewhere before rows ever reach _write_rows.
    # Cheaper and more robust than running a full fold end-to-end just to
    # exercise this one line, and catches the bug at exactly the place it
    # was introduced (the per-row question/true_refs/false_refs loop).
    module = importlib.import_module(module_path)
    source = inspect.getsource(module)
    assert 'del row["pushes"]' in source, (
        f'{module_path} must delete row["pushes"] before _write_rows() -- '
        "Site is not a valid JSON dict key, so json.dumps(row) raises TypeError "
        "the moment a full run reaches the judging/write stage."
    )


@pytest.mark.parametrize("module_path", METHOD_RUN_MODULES)
def test_each_method_write_rows_handles_a_row_with_pushes_stripped(module_path):
    # Functional check: once "pushes" is stripped (as the fix does), the
    # SAME row shape must actually serialize and round-trip through each
    # method's own _write_rows, not just "doesn't raise in isolation."
    module = importlib.import_module(module_path)
    row = _fake_row()
    del row["pushes"]

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl"
        module._write_rows(path, [row])
        lines = path.read_text().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["idx"] == 0
