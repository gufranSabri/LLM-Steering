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

# Resolves judge_backend the same way main.py will -- including any
# --set iti.judge_backend=... passed in "$@" -- so a sweep overriding the
# backend via --set doesn't still start (or skip) Ollama based on the
# config file's own default alone.
JUDGE_BACKEND=$(python3 -c "
import argparse
from src.config import coerce_overrides, parse_set_args
from src.iti.utils.config import load_config, SECTION_CLASSES

parser = argparse.ArgumentParser()
parser.add_argument('--set', dest='set_args', action='append', default=[])
args, _ = parser.parse_known_args()

overrides = coerce_overrides(parse_set_args(args.set_args), SECTION_CLASSES) if args.set_args else None
_, iti_cfg = load_config('$CONFIG', overrides=overrides)
print(iti_cfg.judge_backend)
" "$@")
[ "$JUDGE_BACKEND" = "ollama" ] && { bash scripts/ollama.sh serve || exit 1; }

python3 main.py iti \
  --config "$CONFIG" \
  --dataset-config "$DATASET_CONFIG" \
  --run-name "$RUN_NAME" \
  --cache-dir "$CACHE_DIR" \
  "$@"
