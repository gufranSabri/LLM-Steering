#!/bin/bash
# PCA visualization of steered o_proj.input activations for ITI and
# QKV-Lens (before/after steering + gold-given), one plot per method.
# See src/analysis/pca_steering.py.
#
#   bash scripts/pca_steering.sh [extra pca_steering.py args...]
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python3 -m src.analysis.pca_steering "$@"
