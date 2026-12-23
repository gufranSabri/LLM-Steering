#!/bin/bash
# The detector study (scripts/detector_study.py, results in docs/detector_study.md). The arguments are the steps, e.g.
#   sbatch detector.slurm P0
#   sbatch detector.slurm P2 P3 P4 P5 P6
#SBATCH --job-name=detector
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --open-mode=append
#SBATCH --account=aip-lsigal
#SBATCH --mail-user=ahmed.ghuf@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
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

bash scripts/install.sh --ollama  # P2 judges with Ollama; the other steps only read the judge cache

if ! python -c "
import sys, torch
ok = torch.cuda.is_available()
print('CUDA:', ok, '|', torch.cuda.get_device_name() if ok else 'NONE')
sys.exit(0 if ok else 1)
"; then
  echo "FATAL: no usable CUDA GPU on this node ($(hostname)) -- aborting before running anything on CPU." >&2
  nvidia-smi >&2 || true
  exit 1
fi

python3 scripts/detector_study.py "$@"

python3 scripts/detector_study.py P0
python3 scripts/detector_study.py P2
python3 scripts/detector_study.py P0
python3 scripts/detector_study.py P3
python3 scripts/detector_study.py P4
python3 scripts/detector_study.py P5
python3 scripts/detector_study.py P6



sbatch --time=12:00:00 main.slurm heads weights ownneg scale
sbatch main.slurm loop direction detloss