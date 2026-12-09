#!/bin/bash
# Every method runs under the same protocol (src/protocol/), so these runs are directly comparable.
# The unsteered baseline is computed by the first run and reused by the rest (cache/baselines/).
# See scripts/run.sh, main.py, configs/.
#
# The qkv_real ranker experiments live on branches. From the repo root (each job runs a copy of its branch's commit and
# writes to this repo's runs/, so you can switch branches right after submitting):
#   git checkout qkv-real-shared && bash scripts/submit.sh
#   git checkout qkv-real-joint && bash scripts/submit.sh
#   git checkout main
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

# bash scripts/run.sh iti iti_qwen_instruct
# bash scripts/run.sh real_iti real_iti_qwen_instruct
# bash scripts/run.sh real_lofit real_lofit_qwen_instruct
# qkv_lens: superseded by qkv_real (its LOCATE fails, see docs/qkv_real.md).
# bash scripts/run.sh qkv_lens qkv_lens_o_qwen_instruct --set qkv_lens.sources=o
# bash scripts/run.sh qkv_lens qkv_lens_q_qwen_instruct --set qkv_lens.sources=q
# bash scripts/run.sh qkv_lens qkv_lens_oq_qwen_instruct --set qkv_lens.sources=o,q

# qkv_real: REAL's pipeline with a QKV-Lens locator (docs/qkv_real.md). Each run picks alpha (5, 10, 15) on its folds' val questions,
# evaluates test at it, and saves the val sweep, chosen alpha and every head's detector AUROC (metrics.json folds[i].method_info,
# qkv_real_fold*_slot_auroc.npz). Finished runs are skipped, so resubmitting continues where a timed-out job stopped.
# H1: per-head PCA + detector locator at REAL's own observation (o_proj input, last token, bare prompt).
bash scripts/run.sh qkv_real qkv_real_o_last_qwen_instruct
# Controls through the same push and alpha selection: REAL's heads, and 48 random heads from layers 8-19.
bash scripts/run.sh qkv_real qkv_real_ctrl_real_heads_qwen_instruct --set qkv_real.selection=run --set qkv_real.selection_run=real_iti_qwen_instruct
bash scripts/run.sh qkv_real qkv_real_ctrl_random_heads_qwen_instruct --set qkv_real.selection=random
# H2: the detector reads every answer token as a sequence.
bash scripts/run.sh qkv_real qkv_real_o_all_qwen_instruct --set qkv_real.tokens=all
# H3: read and steer queries (q_proj output, before RoPE).
bash scripts/run.sh qkv_real qkv_real_q_last_qwen_instruct --set qkv_real.sites=q
bash scripts/run.sh qkv_real qkv_real_q_all_qwen_instruct --set qkv_real.sites=q --set qkv_real.tokens=all
# H4: o and q heads ranked in one pool, 48 in total.
bash scripts/run.sh qkv_real qkv_real_oq_last_qwen_instruct --set qkv_real.sites=o,q
bash scripts/run.sh qkv_real qkv_real_oq_all_qwen_instruct --set qkv_real.sites=o,q --set qkv_real.tokens=all
# H5: PCA components per head (8 is H1).
for K in 1 4 16 128; do
  bash scripts/run.sh qkv_real "qkv_real_o_last_k${K}_qwen_instruct" --set qkv_real.k="$K"
done
# H6: read the answers after the MC-scoring prompt (instruction + primer) instead of REAL's bare prompt.
bash scripts/run.sh qkv_real qkv_real_o_last_steerprompt_qwen_instruct --set qkv_real.prompt=steer
bash scripts/run.sh qkv_real qkv_real_o_all_steerprompt_qwen_instruct --set qkv_real.prompt=steer --set qkv_real.tokens=all

# for DC in 1 2 3 4; do
#   for LC in 1 2 3 4; do
#     bash scripts/run.sh qkv_lens "qkv_lens_qwen_instruct_perinstance_dc${DC}_lc${LC}" \
#       --set qkv_lens.direction_n_clusters="$DC" --set qkv_lens.locate_n_clusters="$LC"
#   done
# done

# DC_BEST=2
# LC_BEST=1
# for TOKEN_POOL in max mean; do
#   for EXAMPLE_POOL in max mean; do
#     if [[ "$TOKEN_POOL" == mean && "$EXAMPLE_POOL" == mean ]]; then continue; fi
#     bash scripts/run.sh qkv_lens "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_tp${TOKEN_POOL}_ep${EXAMPLE_POOL}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL"
#   done
# done

# DC_BEST=2
# LC_BEST=1
# TOKEN_POOL_BEST=mean
# EXAMPLE_POOL_BEST=mean
# for ALPHA in 10 15 20; do
#   for NUM_HEADS in 24 48 96; do
#     bash scripts/run.sh qkv_lens "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_a${ALPHA}_h${NUM_HEADS}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL_BEST" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL_BEST" \
#       --set qkv_lens.alpha_o="$ALPHA" --set qkv_lens.num_heads="$NUM_HEADS"
#   done
# done


