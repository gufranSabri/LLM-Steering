#!/bin/bash
# ITI baseline, then qkv_lens's parameter sweep. See scripts/iti.sh,
# scripts/qkv_lens.sh, src/iti/run.py and src/qkv_lens/run.py for what each
# run actually does.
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

# ITI baseline
# bash scripts/iti.sh iti_qwen_instruct

# QKV-Lens parameter sweep: num_heads x alpha, 16 runs sequentially in this
# one job (see configs/qkv_lens.yaml for every other qkv_lens setting).
# Each combination gets its own run_name/out_dir, so none of the 16
# overwrite each other or an earlier single run.
for NUM_HEADS in 20 40 60 80; do
  for ALPHA in 5 10 15 20; do
    bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_h${NUM_HEADS}_a${ALPHA}" \
      --set qkv_lens.num_heads="$NUM_HEADS" \
      --set qkv_lens.alpha="$ALPHA"
  done
done

# Experiment: double the head budget (96 instead of the default 48),
# o_proj steering unchanged. Run on main.
bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_h96 \
  --set qkv_lens.num_heads=96