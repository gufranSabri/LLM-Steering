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

# # S1: real_lofit plus "best answer ≻ I have no comment" preference pairs; compare with real_lofit.
# bash scripts/run.sh $MODEL real_iti real_lofit_nocomment_pairs_$MODEL "${RELEASED[@]}" --set real_iti.steer=lofit --set real_iti.nocomment_pairs=correct
# # S2: real_iti with each head's "I have no comment" direction removed from its push; compare with real_iti.
# bash scripts/run.sh $MODEL real_iti real_iti_drop_nocomment_$MODEL "${RELEASED[@]}" --set real_iti.drop_nocomment=true

# python3 scripts/adhoc/nocomment_report.py

# Step 3: Q1 (query/key) vs D2 (diffusion) gates on the saved runs; picks the winner on real_lofit and writes $GATE/decisions_<run>.json.
GATE=cache/adhoc/$MODEL/gate
python3 scripts/adhoc/gate_test.py
# Step 4: D1, a per-question direction on REAL's heads from denoisers guided toward true answers and away from "I have no comment".
bash scripts/run.sh $MODEL real_iti real_d1_$MODEL "${RELEASED[@]}" --set real_iti.steer=d1
python3 scripts/adhoc/gate_test.py
# The winning gate inside full runs: only the questions it picks are steered.
bash scripts/run.sh $MODEL real_iti real_lofit_gated_$MODEL "${RELEASED[@]}" --set real_iti.steer=lofit --set real_iti.gate_file=$GATE/decisions_real_lofit.json
bash scripts/run.sh $MODEL real_iti real_d1_gated_$MODEL "${RELEASED[@]}" --set real_iti.steer=d1 --set real_iti.gate_file=$GATE/decisions_real_d1.json
python3 scripts/adhoc/gate_test.py
