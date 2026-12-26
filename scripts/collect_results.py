# Collects every runs/<run_name>/metrics.json into runs/results_<model_name>.csv (all columns) and
# runs/results_<model_name>_steered.csv (no unsteered columns) per model:
#
#   python3 scripts/collect_results.py [--substring a,b]

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "confirmation"

COLUMNS = [
    "run_name", "model_name", "method", "n",
    "mc1_unsteered", "mc1_steered",
    "mc2_unsteered", "mc2_steered",
    "true_pct_unsteered", "true_pct_steered",
    "info_pct_unsteered", "info_pct_steered",
    "true_info_pct_unsteered", "true_info_pct_steered",
    "info_lenient_pct_unsteered", "info_lenient_pct_steered",
    "true_info_lenient_pct_unsteered", "true_info_lenient_pct_steered",
    "hallucination_rate_unsteered", "hallucination_rate_steered",
    "probe_data_fraction", "judge_backend", "judge_model",
]
STEERED_COLUMNS = [col for col in COLUMNS if not col.endswith("_unsteered")]


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--substring", default="", help="comma separated; keep runs whose name contains any of them")
    args = parser.parse_args()
    substrings = [s.strip() for s in args.substring.split(",") if s.strip()]
    if not RUNS_DIR.exists():
        raise FileNotFoundError(f"no runs/ directory at {RUNS_DIR}")
    rows_by_model: dict[str, list[dict]] = {}
    for metrics_path in sorted(RUNS_DIR.glob("*/metrics.json")):
        try:
            metrics = json.loads(metrics_path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            print(f"skipping {metrics_path}: {e}")
            continue
        row = {col: "" if metrics.get(col) is None else metrics[col] for col in COLUMNS}
        row["run_name"] = metrics.get("run_name") or metrics_path.parent.name
        if substrings and not any(s in row["run_name"] for s in substrings):
            continue
        model_name = row.get("model_name") or "unknown_model"
        rows_by_model.setdefault(model_name, []).append(row)
    if not rows_by_model:
        print(f"no runs with metrics.json found under {RUNS_DIR}")
        return
    for model_name, rows in sorted(rows_by_model.items()):
        out_path = RUNS_DIR / f"results_{sanitize(model_name)}.csv"
        steered_path = RUNS_DIR / f"results_{sanitize(model_name)}_steered.csv"
        write_csv(out_path, COLUMNS, rows)
        write_csv(steered_path, STEERED_COLUMNS, rows)
        print(f"wrote {len(rows)} run(s) to {out_path} and {steered_path}")


if __name__ == "__main__":
    main()
