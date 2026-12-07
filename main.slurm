#!/bin/bash
# ITI baseline (this repo's own port), real_iti/real_lofit (REAL's VQ-AE+AUC
# LOCATE reproduced from docs/real.pdf, paired with ITI's mass-mean DIRECTION
# or LoFiT's own DPO bias tuning respectively), then qkv_lens with
# per-instance DIRECTION (proposal 3e) and its dc x lc sweep -- all one
# submission, each run analyzed with the same whole-method diagnostics
# (scripts/adhoc/analyze_single_run.py / analyze_perinstance_sweep.py) so
# every method in this investigation is checked the same way.
# See scripts/iti.sh, scripts/real_iti.sh, scripts/real_lofit.sh,
# scripts/qkv_lens.sh, src/iti/run.py, src/real_iti/run.py,
# src/real_lofit/run.py, src/qkv_lens/run.py.
# Superseded sweep history (mass_mean, 3c, q_proj/both, num_heads/alpha sweeps) is in legacy/main.slurm.history.
#SBATCH --job-name=iti_qkv_lens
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash scripts/install.sh --ollama #--bleurt

if ! python -c "
import sys, torch
ok = torch.cuda.is_available()
print('CUDA:', ok, '|', torch.cuda.get_device_name() if ok else 'NONE')
sys.exit(0 if ok else 1)
"; then
  echo "FATAL: no usable CUDA GPU on this node ($(hostname)) -- aborting before running anything on CPU." >&2
  exit 1
fi

export DATASET_CONFIG=configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml

# ITI baseline (this repo's own port) + the same whole-method diagnostics every other run here gets.
# bash scripts/iti.sh iti_qwen_instruct

bash scripts/real_iti.sh real_iti_qwen_instruct
bash scripts/real_lofit.sh real_lofit_qwen_instruct

# for DC in 1 2 3 4; do
#   for LC in 1 2 3 4; do
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC}_lc${LC}" \
#       --set qkv_lens.direction_n_clusters="$DC" --set qkv_lens.locate_n_clusters="$LC"
#   done
# done


# DC_BEST=2
# LC_BEST=1
# for TOKEN_POOL in max mean; do
#   for EXAMPLE_POOL in max mean; do
#     if [[ "$TOKEN_POOL" == mean && "$EXAMPLE_POOL" == mean ]]; then continue; fi
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_tp${TOKEN_POOL}_ep${EXAMPLE_POOL}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL"
#   done
# done


# DC_BEST=2
# LC_BEST=1
# TOKEN_POOL_BEST=mean
# EXAMPLE_POOL_BEST=mean
# for ALPHA in 10 15 20; do
#   for NUM_HEADS in 24 48 96; do
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_a${ALPHA}_h${NUM_HEADS}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL_BEST" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL_BEST" \
#       --set qkv_lens.alpha="$ALPHA" --set qkv_lens.num_heads="$NUM_HEADS"
#   done
# done
