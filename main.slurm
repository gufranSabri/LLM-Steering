#!/bin/bash
# Every method runs under the same protocol (src/protocol/), so these runs are directly comparable.
# The unsteered baseline is computed by the first run and reused by the rest (cache/baselines/).
# See scripts/run.sh, main.py, configs/.
# The arguments are detector-guided variants (src/detsteer/), run one after another; after each, docs/detsteer_results.md is rewritten and pushed:
#   sbatch main.slurm                                            # all seven
#   sbatch --time=12:00:00 main.slurm heads weights ownneg scale # some of them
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
#SBATCH --mem=48G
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
export OLLAMA_HOST=127.0.0.1:$((11434 + ${SLURM_JOB_ID:-0} % 500))  # one judge server per job, even when two share a node

bash scripts/install.sh --ollama  # no-op unless protocol.judge_backend is ollama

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

# Llama-2-7B-Chat, one of the two models REAL reports free-form Truth/Info for; resubmitting skips runs that have a metrics.json.
MODEL=llama2_7b_chat
export MODEL_CONFIG=configs/models/$MODEL.yaml
# Every REAL run steers REAL's released heads for this model, the ones behind the paper's numbers.
RELEASED=(--set real_iti.head_sorted_dir=src/real_common/released_head_sorted --set real_iti.ranking_model_name=llama2-chat-7B)

# bash scripts/run.sh $MODEL iti iti_$MODEL
# bash scripts/run.sh $MODEL real_iti real_iti_$MODEL "${RELEASED[@]}"
# bash scripts/run.sh $MODEL real_iti real_lofit_$MODEL "${RELEASED[@]}" --set real_iti.steer=lofit

# The first run tunes q and v on the validation questions; the other two reuse that from cache/disco and cache/judge.
# bash scripts/run.sh $MODEL disco disco_qv_$MODEL
# bash scripts/run.sh $MODEL disco disco_q_$MODEL --set disco.site=q
# bash scripts/run.sh $MODEL disco disco_v_$MODEL --set disco.site=v

# Detector-guided steering on REAL-LoFiT (docs/detector_findings.md), least intervention first; configs/detsteer.yaml holds the shared settings.
declare -A EXTRA=([direction]="--set detsteer.steer=iti")
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(heads weights ownneg scale loop direction detloss)
for VARIANT in "${VARIANTS[@]}"; do
  bash scripts/run.sh $MODEL detsteer detsteer_${VARIANT}_$MODEL --set detsteer.variant=$VARIANT ${EXTRA[$VARIANT]:-}
  bash scripts/publish_results.sh "$VARIANT (exit $?)"
done
