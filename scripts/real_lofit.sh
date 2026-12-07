#!/bin/bash
# real_lofit method: REAL's VQ-AE+AUC LOCATE -> LoFiT's DPO bias tuning
# (DIRECTION) -> STEER -> judge-based eval. See src/real_lofit/.
#
#   bash scripts/real_lofit.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/real_lofit.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/real_lofit.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml}
CACHE_DIR=${CACHE_DIR:-cache/real_lofit}
RUNS_ROOT=${RUNS_ROOT:-runs}

if [[ -f "$RUNS_ROOT/$RUN_NAME/metrics.json" ]]; then
  echo "[real_lofit.sh] $RUNS_ROOT/$RUN_NAME/metrics.json already exists -- skipping $RUN_NAME"
  exit 0
fi

python3 main.py real_lofit \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
