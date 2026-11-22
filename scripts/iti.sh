#!/bin/bash
# ITI (Inference-Time Intervention) method: get activations -> 2-fold CV of
# LOCATE -> DIRECTION -> STEER -> Novita-judged eval. See src/iti/.
#
#   bash scripts/iti.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/iti.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/iti.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/llama3.1_8b.yaml}
CACHE_DIR=${CACHE_DIR:-cache/iti}

python3 main.py iti \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
