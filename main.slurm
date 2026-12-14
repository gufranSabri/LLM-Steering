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

# cd /project/6101771/ahmedubc/steer && PYTHONPATH=. python3 scripts/adhoc/real_ablations.py --folds 0 1


# export MODEL_CONFIG=configs/models/qwen2.5_7b_instruct.yaml

# bash scripts/run.sh iti iti_qwen_instruct
# bash scripts/run.sh real_iti real_iti_qwen_instruct_again
# bash scripts/run.sh real_iti real_lofit_qwen_instruct --set real_iti.steer=lofit

# Llama-2-7B: every step skips finished work (runs with a metrics.json, cached scores), so resubmitting resumes; reports in analysis/llama2_7b/.
export MODEL_CONFIG=configs/models/llama2_7b.yaml
ALIAS=llama2_7b

# Done in job 8749535 (results in runs/*_llama2_7b, reports in analysis/llama2_7b/); uncomment to redo.
bash scripts/run.sh iti iti_llama2_7b

bash scripts/run.sh real_iti real_iti_llama2_7b
bash scripts/run.sh real_iti real_lofit_llama2_7b --set real_iti.steer=lofit

bash scripts/run.sh diffusion_iti diffusion_iti_llama2_7b
bash scripts/run.sh diffusion_iti diffusion_lofit_llama2_7b --set diffusion_iti.steer=lofit

bash scripts/run.sh qkvlens_iti qkvlens_iti_llama2_7b
bash scripts/run.sh qkvlens_iti qkvlens_lofit_llama2_7b --set qkvlens_iti.steer=lofit
