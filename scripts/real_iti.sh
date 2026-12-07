#!/bin/bash
# real_iti method: REAL's VQ-AE+AUC LOCATE -> ITI's mass-mean DIRECTION
# (adaptively weighted) -> STEER -> judge-based eval. See src/real_iti/.
#
#   bash scripts/real_iti.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/real_iti.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/real_iti.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml}
CACHE_DIR=${CACHE_DIR:-cache/real_iti}
RUNS_ROOT=${RUNS_ROOT:-runs}

if [[ -f "$RUNS_ROOT/$RUN_NAME/metrics.json" ]]; then
  echo "[real_iti.sh] $RUNS_ROOT/$RUN_NAME/metrics.json already exists -- skipping $RUN_NAME"
  exit 0
fi

python3 main.py real_iti \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
