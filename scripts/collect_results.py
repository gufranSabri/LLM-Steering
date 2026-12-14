# Collects every runs/<run_name>/metrics.json into one runs/results_<model_name>.csv per model:
#
#   python3 scripts/collect_results.py

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"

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


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def main() -> None:
    if not RUNS_DIR.exists():
        raise FileNotFoundError(f"no runs/ directory at {RUNS_DIR}")
    rows_by_model: dict[str, list[dict]] = {}
    for metrics_path in sorted(RUNS_DIR.glob("*/metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        row = {col: metrics.get(col) for col in COLUMNS} | {"run_name": metrics.get("run_name", metrics_path.parent.name)}
        model_name = row.get("model_name") or "unknown_model"
        rows_by_model.setdefault(model_name, []).append(row)
    if not rows_by_model:
        print(f"no runs with metrics.json found under {RUNS_DIR}")
        return
    for model_name, rows in sorted(rows_by_model.items()):
        out_path = RUNS_DIR / f"results_{sanitize(model_name)}.csv"
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} run(s) to {out_path}")


if __name__ == "__main__":
    main()
