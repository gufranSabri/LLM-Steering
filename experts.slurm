#!/bin/bash
# docs/experts.md: a truth expert and an informativeness expert mixed at the word probabilities, on all 817 questions.
#   sbatch experts.slurm                      # the method
#   sbatch experts.slurm inside one_sided     # versions with one part changed, one after another
#SBATCH --job-name=experts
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
# inside: both pushes in one copy of the model; one_sided: no reversed copies; truth, info: one expert alone.
declare -A EXTRA=([main]="" [inside]="--set experts.mix=inside --set experts.mirror=false" [one_sided]="--set experts.mirror=false"
  [truth]="--set experts.info_weight=0" [info]="--set experts.truth_weight=0")
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(main)
for VARIANT in "${VARIANTS[@]}"; do
  if [[ ! -v "EXTRA[$VARIANT]" ]]; then
    echo "unknown version '$VARIANT'; available: ${!EXTRA[*]}" >&2
    exit 1
  fi
done
STATUS=0
for VARIANT in "${VARIANTS[@]}"; do
  RUN=experts_${VARIANT}_$MODEL
  [ "$VARIANT" = main ] && RUN=experts_$MODEL
  bash scripts/run.sh $MODEL experts $RUN ${EXTRA[$VARIANT]} || STATUS=1
  python scripts/collect_results.py
done
exit $STATUS
