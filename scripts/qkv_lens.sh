#!/bin/bash
# qkv_lens method: LOCATE (src/qkv_lens/locate.py) -> per-instance DIRECTION -> STEER -> judge-based eval. Usage: bash scripts/qkv_lens.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/qkv_lens.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/qkv_lens.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml}
CACHE_DIR=${CACHE_DIR:-cache/qkv_lens}
RUNS_ROOT=${RUNS_ROOT:-runs}

if [[ -f "$RUNS_ROOT/$RUN_NAME/metrics.json" ]]; then
  echo "[qkv_lens.sh] $RUNS_ROOT/$RUN_NAME/metrics.json already exists -- skipping $RUN_NAME"
  exit 0
fi

python3 main.py qkv_lens \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
