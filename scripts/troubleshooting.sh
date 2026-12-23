#!/bin/bash
# Interactive pipeline. Run command-by-command in an interactive SLURM
# terminal -- not meant to be executed as a whole.

# ── STEP 0: ALLOCATE (run ONE of these) ────────────────────────────────────

# salloc --gpus-per-node=l40s:1 --cpus-per-task=24 --mem=24G --time=3:00:00 --account=aip-lsigal
# salloc --gpus-per-node=l40s:1 --cpus-per-task=24 --mem=24G --time=12:00:00 --account=aip-lsigal
# salloc --gpus-per-node=h100:1 --cpus-per-task=24 --mem=24G --time=3:00:00 --account=aip-lsigal

# ── STEP 1: ENVIRONMENT ────────────────────────────────────────────────────
# scripts/install.sh is the single source of truth for dependencies -- there
# is no requirements.txt.

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.11.5
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

# HF_TOKEN must already be set in your environment -- never hardcode a token here.
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
˜
bash scripts/install.sh #--ollama

# ── STEP 2: RUN A METHOD ────────────────────────────────────────────────────
# Every method shares configs/default.yaml's protocol section; override with --set.

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

bash scripts/run.sh qwen2.5_7b_instruct iti iti_qwen_instruct
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct_released --set real_iti.head_sorted_dir=src/real_common/released_head_sorted
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_lofit_qwen_instruct --set real_iti.steer=lofit

# REAL's release trains ITI's probes on 50% of the data:
bash scripts/run.sh qwen2.5_7b_instruct iti iti_qwen_instruct_p0.5 --set protocol.probe_data_fraction=0.5

# Paper Table 3's judge:
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct_gpt5mini --set protocol.judge_backend=openai --set protocol.judge_model=gpt-5-mini

# Another model:
bash scripts/run.sh llama_7b iti iti_llama7b

