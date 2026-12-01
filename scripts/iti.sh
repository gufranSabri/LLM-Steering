#!/bin/bash
# ITI (Inference-Time Intervention) method: get activations -> 2-fold CV of
# LOCATE -> DIRECTION -> STEER -> judge-based eval. See src/iti/.
#
#   bash scripts/iti.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/iti.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/iti.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/qwen2.5_7b.yaml}
CACHE_DIR=${CACHE_DIR:-cache/iti}

# Ollama (judge_backend=ollama) is started lazily by src/_vendor/llm_judge.py
# on first judging call, not here -- that keeps it off the GPU while the
# experiment model is doing LOCATE/DIRECTION/STEER.

python3 main.py iti \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
