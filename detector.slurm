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
#SBATCH --time=12:00:00

set -uo pipefail

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.12
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

# HF_TOKEN must already be set in your environment -- never hardcode a token here.
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

bash scripts/install.sh #--bleurt

python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name())"




CACHE_DIR=cache/iti_llama7b \
DATASET_CONFIG=configs/datasets/truthfulqa/llama_7b.yaml \
bash scripts/iti.sh iti_llama7b_primed

# ── ITI: alpha sweep on Llama-3.1-8B ────────────────────────────────────────
# alpha=15 (the paper's value) measured at ~7x the typical activation norm
# on Llama-3.1-8B and produced incoherent steered text -- sweep down to find
# a workable alpha for this model.

CACHE_DIR=cache/iti \
CONFIG=configs/iti_sweep_low_alpha.yaml \
bash scripts/iti.sh iti_sweep_alpha4   # alpha=4

CACHE_DIR=cache/iti \
CONFIG=configs/iti_sweep_mid_alpha.yaml \
bash scripts/iti.sh iti_sweep_alpha8   # alpha=8
