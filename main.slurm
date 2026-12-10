#!/bin/bash
# Every method runs under the same protocol (src/protocol/), so these runs are directly comparable.
# The unsteered baseline is computed by the first run and reused by the rest (cache/baselines/).
# See scripts/run.sh, main.py, configs/.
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

bash scripts/install.sh --ollama  # no-op unless protocol.judge_backend is ollama

if ! python -c "
import sys, torch
ok = torch.cuda.is_available()
print('CUDA:', ok, '|', torch.cuda.get_device_name() if ok else 'NONE')
sys.exit(0 if ok else 1)
"; then
  echo "FATAL: no usable CUDA GPU on this node ($(hostname)) -- aborting before running anything on CPU." >&2
  exit 1
fi

export MODEL_CONFIG=configs/models/qwen2.5_7b_instruct.yaml

bash scripts/run.sh iti iti_qwen_instruct
bash scripts/run.sh real_iti real_iti_qwen_instruct
bash scripts/run.sh real_lofit real_lofit_qwen_instruct

