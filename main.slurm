#!/bin/bash
# Runs scripts/methods/<method>.sh for every method named, one after another:
#   sbatch main.slurm push_decomp
#   MODEL=llama2_7b sbatch main.slurm iti real_lofit
#SBATCH --job-name=steer
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --open-mode=append
#SBATCH --account=aip-lsigal
#SBATCH --mail-user=ahmed.ghuf@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00

set -uo pipefail

METHODS=("$@")
if [ ${#METHODS[@]} -eq 0 ]; then
  echo "usage: sbatch main.slurm <method> ...   (iti real_iti real_lofit disco push_decomp)" >&2
  exit 1
fi
for METHOD in "${METHODS[@]}"; do
  [ -f "configs/$METHOD.yaml" ] || { echo "unknown method '$METHOD': no configs/$METHOD.yaml" >&2; exit 1; }
done

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.12
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

# HF_TOKEN must already be set in your environment, never hardcode a token here.
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OLLAMA_HOST=127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 500))  # one judge server per job, even when two share a node

bash scripts/install.sh --ollama  # no-op unless protocol.judge_backend is ollama

if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "FATAL: no usable CUDA GPU on $(hostname)" >&2
  exit 1
fi

STATUS=0
for METHOD in "${METHODS[@]}"; do
  bash scripts/methods/$METHOD.sh ${MODEL:-llama2_7b_chat} || STATUS=1
  python scripts/collect_results.py
done
exit $STATUS
