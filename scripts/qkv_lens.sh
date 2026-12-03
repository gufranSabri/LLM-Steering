#!/bin/bash
# qkv_lens method: same LOCATE -> DIRECTION -> STEER -> judge-based eval
# pipeline as ITI, differing only in LOCATE (see src/qkv_lens/locate.py).
# The default DATASET_CONFIG is Qwen2.5-7B-INSTRUCT, matching the detector
# at detectors/qwen2.5_7b_instruct_truthfulqa_fold{0,1} (trained on the
# exact steering-time prompt -- see QKV-Lens/configs/truthfulqa/
# qwen2.5_7b_instruct.yaml). Override DATASET_CONFIG for the base model,
# but note no equivalent base-model detector exists yet.
#
#   bash scripts/qkv_lens.sh <run_name> [extra main.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RUN_NAME=${1:?usage: bash scripts/qkv_lens.sh <run_name> [extra args...]}
shift || true

CONFIG=${CONFIG:-configs/qkv_lens.yaml}
DATASET_CONFIG=${DATASET_CONFIG:-configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml}
CACHE_DIR=${CACHE_DIR:-cache/qkv_lens}

# Ollama (judge_backend=ollama) is started lazily by src/_vendor/llm_judge.py
# on first judging call, not here -- that keeps it off the GPU while the
# experiment model is doing LOCATE/DIRECTION/STEER.

python3 main.py qkv_lens \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
