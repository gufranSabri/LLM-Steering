#!/bin/bash
#   bash main.sh        the main command of each method on the three chat models, no ablations
# A run that already has a runs/<name>/metrics.json is skipped.



export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OLLAMA_HOST=127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 500))  # one judge server per job, even when two share a node

cd "$(dirname "$0")"
set -a; source .env; set +a

bash scripts/install.sh --ollama  # no-op unless protocol.judge_backend is ollama

if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "FATAL: no usable CUDA GPU on $(hostname)" >&2
  exit 1
fi

EVALS=protocol.evals=hallucination,truth_info,info_lenient  # the same judges for every method; push_decomp.yaml already has them

# Llama-2-7B-Chat
# python main.py --config configs/iti.yaml --set model=llama2_7b_chat $EVALS
# python main.py --config configs/real_iti.yaml --set model=llama2_7b_chat $EVALS
# python main.py --config configs/real_lofit.yaml --set model=llama2_7b_chat $EVALS
# python main.py --config configs/push_decomp.yaml --set model=llama2_7b_chat $EVALS

# Qwen2.5-7B-Instruct
python main.py --config configs/real_lofit.yaml --set model=qwen2.5_7b_instruct $EVALS
python main.py --config configs/push_decomp.yaml --set model=qwen2.5_7b_instruct $EVALS
python main.py --config configs/iti.yaml --set model=qwen2.5_7b_instruct $EVALS

# Llama-3.1-8B-Instruct: REAL released no head scores for it, so real_lofit trains them and push_decomp reuses them.
# python main.py --config configs/iti.yaml --set model=llama3.1_8b_instruct $EVALS
python main.py --config configs/real_lofit.yaml --set model=llama3.1_8b_instruct locate.released=false $EVALS
python main.py --config configs/push_decomp.yaml --set model=llama3.1_8b_instruct locate.released=false $EVALS



python scripts/collect_results.py
