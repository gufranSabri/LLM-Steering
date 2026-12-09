#!/bin/bash
# Runs one method under the shared protocol, skipping it if runs/<run_name>/metrics.json already exists.
#
#   bash scripts/run.sh <method> <run_name> [--set section.key=value ...]
#   MODEL_CONFIG=configs/models/qwen2.5_7b.yaml bash scripts/run.sh iti iti_qwen_base
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

METHOD=${1:?usage: bash scripts/run.sh <iti|real_iti|real_lofit|qkv_lens|qkv_real> <run_name> [extra main.py args...]}
RUN_NAME=${2:?usage: bash scripts/run.sh <method> <run_name> [extra main.py args...]}
shift 2

MODEL_CONFIG=${MODEL_CONFIG:-configs/models/qwen2.5_7b_instruct.yaml}
RUNS_ROOT=${RUNS_ROOT:-runs}

if [[ -f "$RUNS_ROOT/$RUN_NAME/metrics.json" ]]; then
  echo "[run.sh] $RUNS_ROOT/$RUN_NAME/metrics.json already exists -- skipping $RUN_NAME"
  exit 0
fi

python3 main.py "$METHOD" --run-name "$RUN_NAME" --model-config "$MODEL_CONFIG" --set "runs_root=$RUNS_ROOT" "$@"
