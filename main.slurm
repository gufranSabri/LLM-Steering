#!/bin/bash
# ITI baseline, then qkv_lens LOCATE variants 4a/4b (each on its own git
# branch, checked out in turn). See scripts/iti.sh, scripts/qkv_lens.sh,
# src/iti/run.py and src/qkv_lens/run.py for what each run actually does.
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



# Qwen2.5-7B-Instruct: we already have a QKV-Lens detector trained for it
# (detectors/qwen2.5_7b_instruct_truthfulqa) and both MC1/MC2 and True*Info
# baselines to compare against for this variant, unlike the base model.
export DATASET_CONFIG=configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml

# ITI baseline (main branch) -- run first so qkv_lens has something to
# compare against.
bash scripts/iti.sh iti_qwen_instruct

# qkv_lens, one branch per LOCATE variant (4a: attribution replaces the
# probe outright, 4b: attribution as a candidate prior + probe tie-break).
# Each branch only differs in src/qkv_lens/locate.py; everything else
# (run.py/direction.py/config) is identical, so the same script works for
# both once checked out.
git checkout qkv-lens-4a
bash scripts/qkv_lens.sh qkv_lens_4a_qwen_instruct

git checkout qkv-lens-4b
bash scripts/qkv_lens.sh qkv_lens_4b_qwen_instruct

git checkout main