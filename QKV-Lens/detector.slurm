#!/bin/bash
# Batch job for the detector stage (extract + train + test).
#SBATCH --job-name=mains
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

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.11.5
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"

# HF_TOKEN must be set by the caller's environment (e.g. exported in
# ~/.bashrc or passed via `sbatch --export`) -- never hardcode a token here.
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache

bash scripts/install.sh --bleurt --baselines --ollama || exit 1

# LABEL_MODE=ollama: truthfulqa's prompt_template is the exact steering-time
# prompt (configs/truthfulqa/qwen2.5_7b_instruct.yaml), so its judge must
# match steering-time's too (qwen3.8:27b via Ollama) -- the default "api"
# mode would label with a different judge entirely, which is the exact
# detector/judge mismatch that once made this detector score near-chance
# on steering-time text (see docs/qkv_lens_improvement_plan.md Step 0).
LABEL_MODE=ollama bash extract_all.sh
bash train_all.sh
bash train_truthfulqa_folds.sh