#!/bin/bash
# Runs one method on one model under the shared protocol, skipping it if runs/<run_name>/metrics.json already exists.
#
#   bash scripts/run.sh <model> <method> <run_name> [--set section.key=value ...]
#   bash scripts/run.sh llama2_7b iti iti_llama2_7b
#   bash scripts/run.sh llama2_7b real_iti real_lofit_llama2_7b --set real_iti.steer=lofit
#
# <model> is a file name in configs/models/ without .yaml, or a path to a model config.
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

USAGE="usage: bash scripts/run.sh <model> <iti|real_iti|disco|detsteer|lens_teach|phased> <run_name> [--set section.key=value ...]"
MODEL=${1:?$USAGE}
METHOD=${2:?$USAGE}
RUN_NAME=${3:?$USAGE}
shift 3

MODEL_CONFIG="configs/models/$MODEL.yaml"
[[ -f "$MODEL" ]] && MODEL_CONFIG="$MODEL"
if [[ ! -f "$MODEL_CONFIG" ]]; then
  echo "[run.sh] unknown model '$MODEL'; available: $(ls configs/models | sed 's/\.yaml$//' | tr '\n' ' ')" >&2
  exit 1
fi
RUNS_ROOT=${RUNS_ROOT:-runs}

if [[ -f "$RUNS_ROOT/$RUN_NAME/metrics.json" ]]; then
  echo "[run.sh] $RUNS_ROOT/$RUN_NAME/metrics.json already exists -- skipping $RUN_NAME"
  exit 0
fi

python3 main.py "$METHOD" --run-name "$RUN_NAME" --model-config "$MODEL_CONFIG" --set "runs_root=$RUNS_ROOT" "$@"
