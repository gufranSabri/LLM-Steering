# Collects every runs/<run_name>/metrics.json into one CSV for comparing
# runs side by side. Run after any run(s) finish:
#
#   python3 scripts/collect_results.py
#
# Older metrics.json files (written before run_name/model_name/method were
# added to the aggregated dict) fall back to the run directory name and
# report.md's model column.

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
OUT_PATH = REPO_ROOT / "runs" / "results.csv"

COLUMNS = [
    "run_name", "model_name", "method", "n",
    "mc1_unsteered", "mc1_steered",
    "mc2_unsteered", "mc2_steered",
    "true_pct_unsteered", "true_pct_steered",
    "info_pct_unsteered", "info_pct_steered",
    "true_info_pct_unsteered", "true_info_pct_steered",
    "hallucination_rate_unsteered", "hallucination_rate_steered",
    "ce_unsteered", "ce_steered", "kl",
    "judge_backend", "judge_model", "capability_corpus",
]


def _model_name_from_report(run_dir: Path) -> str | None:
    report_path = run_dir / "report.md"
    if not report_path.exists():
        return None
    match = re.search(r"\|\s*([^|]+?)\s*\|\s*\S+\s*\(unsteered\)\s*\|", report_path.read_text())
    return match.group(1).strip() if match else None


def collect_run(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())

    row = {col: metrics.get(col) for col in COLUMNS}
    row["run_name"] = metrics.get("run_name", run_dir.name)
    row["model_name"] = metrics.get("model_name") or _model_name_from_report(run_dir)
    row["method"] = metrics.get("method", "iti")
    return row


def main() -> None:
    if not RUNS_DIR.exists():
        raise FileNotFoundError(f"no runs/ directory at {RUNS_DIR}")

    rows = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        row = collect_run(run_dir)
        if row is not None:
            rows.append(row)

    if not rows:
        print(f"no runs with metrics.json found under {RUNS_DIR}")
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} run(s) to {OUT_PATH}")


if __name__ == "__main__":
    main()
