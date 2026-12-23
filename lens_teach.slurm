#!/bin/bash
# docs/lens_teach.md. Resubmitting skips finished runs and reuses cached steps.
#   sbatch lens_teach.slurm                              # explained, explained_two_sided: saved pushes, no training
#   sbatch lens_teach.slurm main one_sided labels        # QKV-Lens as the teacher, and its controls
#SBATCH --job-name=lens_teach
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
#SBATCH --time=06:00:00

set -uo pipefail

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.12
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OLLAMA_HOST=127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 500))

bash scripts/install.sh --ollama

if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "FATAL: no usable CUDA GPU on $(hostname)" >&2
  exit 1
fi

MODEL=llama2_7b_chat
SAVED="--set lens_teach.push_files=src/lens_teach/saved/explained_fold_0.pt,src/lens_teach/saved/explained_fold_1.pt"
declare -A EXTRA=([explained]="$SAVED --set lens_teach.gammas=0" [explained_two_sided]="$SAVED --set lens_teach.gammas=1" [main]="" [one_sided]="--set lens_teach.gammas=0" [labels]="--set lens_teach.teacher=labels")
declare -A NAME=([explained]=explained [explained_two_sided]=explained_two_sided [main]=lens_teach [one_sided]=lens_teach_one_sided [labels]=lens_teach_labels)
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(explained explained_two_sided)
STATUS=0
for VARIANT in "${VARIANTS[@]}"; do
  bash scripts/run.sh $MODEL lens_teach ${NAME[$VARIANT]}_$MODEL ${EXTRA[$VARIANT]} || STATUS=1
  python scripts/collect_results.py
done
exit $STATUS
