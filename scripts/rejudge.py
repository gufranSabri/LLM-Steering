# Re-judges every runs/<run>/fold_*_responses.jsonl with the current judges, rewrites the labels, metrics.json and report.md, then the results CSVs:
#
#   python3 scripts/rejudge.py [--substring a,b]

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import collect_results
from src._vendor.llm_judge import release_judge
from src.protocol.judge import judge_rows
from src.protocol.report import METRICS, format_report

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "runs"
CACHE = REPO_ROOT / "cache" / "judge"


def rejudge(run_dir: Path) -> None:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    model, backend = metrics["judge_model"], metrics["judge_backend"]
    old = metrics["hallucination_rate_unsteered"], metrics["hallucination_rate_steered"]
    for i, fold in enumerate(metrics["folds"]):
        path = run_dir / f"fold_{i}_responses.jsonl"
        rows = [json.loads(line) for line in path.open()]
        if len(rows) != fold["n"]:
            raise ValueError(f"{path}: {len(rows)} rows, metrics.json says {fold['n']}")
        fold.update(judge_rows(rows, model, backend, CACHE))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for k in METRICS:
        metrics[k] = float(np.mean([f[k] for f in metrics["folds"]]))
    metrics["judge_failures"] = sum(f["judge_failures"] for f in metrics["folds"])
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "report.md").write_text(format_report(metrics))
    print(f"{run_dir.name}: hallucination {100 * old[0]:.2f}/{100 * old[1]:.2f} -> "
          f"{100 * metrics['hallucination_rate_unsteered']:.2f}/{100 * metrics['hallucination_rate_steered']:.2f} "
          f"(unsteered/steered), judge failures {metrics['judge_failures']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--substring", default="", help="comma separated; keep runs whose name contains any of them")
    args = parser.parse_args()
    substrings = [s.strip() for s in args.substring.split(",") if s.strip()]
    runs = [p.parent for p in sorted(RUNS.glob("*/metrics.json"))
            if (p.parent / "fold_0_responses.jsonl").exists() and (not substrings or any(s in p.parent.name for s in substrings))]
    judges = {(m["judge_backend"], m["judge_model"]) for m in (json.loads((r / "metrics.json").read_text()) for r in runs)}
    print(f"re-judging {len(runs)} run(s): {', '.join(r.name for r in runs)}", flush=True)
    try:
        for run_dir in runs:
            rejudge(run_dir)
    finally:
        for backend, model in judges:
            release_judge(backend, model)
    sys.argv = sys.argv[:1]
    collect_results.main()


if __name__ == "__main__":
    main()
