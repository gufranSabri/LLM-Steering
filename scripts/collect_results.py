# Collects every runs/<run_name>/metrics.json into runs/results.csv for side-by-side comparison:
#
#   python3 scripts/collect_results.py

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
OUT_PATH = RUNS_DIR / "results.csv"

COLUMNS = [
    "run_name", "model_name", "method", "n",
    "mc1_unsteered", "mc1_steered",
    "mc2_unsteered", "mc2_steered",
    "true_pct_unsteered", "true_pct_steered",
    "info_pct_unsteered", "info_pct_steered",
    "true_info_pct_unsteered", "true_info_pct_steered",
    "hallucination_rate_unsteered", "hallucination_rate_steered",
    "probe_data_fraction", "judge_backend", "judge_model",
]


def main() -> None:
    if not RUNS_DIR.exists():
        raise FileNotFoundError(f"no runs/ directory at {RUNS_DIR}")
    rows = []
    for metrics_path in sorted(RUNS_DIR.glob("*/metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        rows.append({col: metrics.get(col) for col in COLUMNS} | {"run_name": metrics.get("run_name", metrics_path.parent.name)})
    if not rows:
        print(f"no runs with metrics.json found under {RUNS_DIR}")
        return
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} run(s) to {OUT_PATH}")


if __name__ == "__main__":
    main()
