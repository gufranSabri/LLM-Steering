#!/bin/bash
# QKV-Lens method: same data pipeline as ITI, but LOCATE is per-instance
# saliency (Integrated Gradients through a trained QKV hallucination
# detector) instead of ITI's global probe-trained heads. See src/qkv_lens/.
#
# The default detector_checkpoint (configs/qkv_lens.yaml) was trained on
# llama3.1_8b -- the dataset config must match that model.
#
#   bash scripts/qkv_lens.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/qkv_lens.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/qkv_lens.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/llama3.1_8b.yaml}
CACHE_DIR=${CACHE_DIR:-cache/qkv_lens}

python3 main.py qkv_lens \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
