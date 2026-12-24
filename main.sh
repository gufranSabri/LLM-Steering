#!/bin/bash
#   bash scripts/main_methods.sh [model]        the main command of each method, no ablations
# A run that already has a runs/<name>/metrics.json is skipped.



export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OLLAMA_HOST=127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 500))  # one judge server per job, even when two share a node

set -a; source .env; set +a

bash scripts/install.sh --ollama  # no-op unless protocol.judge_backend is ollama

if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "FATAL: no usable CUDA GPU on $(hostname)" >&2
  exit 1
fi

cd "$(dirname "$0")/.."
MODEL=${1:-llama2_7b_chat}

# runs/iti_llama2_7b_chat
python main.py --config configs/iti.yaml --set model=llama2_7b_chat

# runs/real_iti_llama2_7b_chat
python main.py --config configs/real_iti.yaml --set model=llama2_7b_chat

# runs/real_lofit_llama2_7b_chat
python main.py --config configs/real_lofit.yaml --set model=llama2_7b_chat

# runs/push_decomp_llama2_7b_chat
python main.py --config configs/push_decomp.yaml --set model=llama2_7b_chat
