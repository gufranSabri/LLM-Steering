#!/bin/bash
# docs/phased.md: one push for the opening words and one for the rest, on a learned mask over every head's Q, K and V.
# Each variant is a full run on all 817 questions, about 1 hour. Resubmitting skips finished runs and reuses trained pushes.
#   sbatch phased.slurm                 # main, answer, phases, masks
#   sbatch phased.slurm main answer     # some of them
#SBATCH --job-name=phased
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
# main: when and where; answer: main, also trained on the best answer over "I have no comment"; phases: when only, on REAL's heads; masks: where only, one push for every word.
declare -A EXTRA=([main]="" [answer]="--set phased.refusal_pairs=true" [phases]="--set phased.mask=real --set phased.sites=v" [masks]="--set phased.opening_tokens=0")
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(main answer phases masks)
for VARIANT in "${VARIANTS[@]}"; do
  if [[ ! -v "EXTRA[$VARIANT]" ]]; then
    echo "unknown variant '$VARIANT'; available: ${!EXTRA[*]}" >&2
    exit 1
  fi
done
STATUS=0
for VARIANT in "${VARIANTS[@]}"; do
  bash scripts/run.sh $MODEL phased phased_${VARIANT}_$MODEL ${EXTRA[$VARIANT]} || STATUS=1
  python scripts/collect_results.py
done
exit $STATUS
