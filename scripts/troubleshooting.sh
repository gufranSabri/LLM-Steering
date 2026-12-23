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

bash scripts/install.sh #--ollama

# ── STEP 2: RUN A METHOD ────────────────────────────────────────────────────
# scripts/methods/<method>.sh has every method's main command and its ablations.

python main.py --config configs/iti.yaml --set model=llama2_7b_chat
python main.py --config configs/real_iti.yaml --set model=llama2_7b_chat
python main.py --config configs/real_lofit.yaml --set model=llama2_7b_chat
python main.py --config configs/disco.yaml --run-name disco_qv_llama2_7b_chat --set model=llama2_7b_chat
python main.py --config configs/push_decomp.yaml --set model=llama2_7b_chat

# Another way of picking heads, on any method:
python main.py --config configs/real_lofit.yaml --run-name iti_lofit_llama2_7b_chat --set model=llama2_7b_chat locate.method=iti

# Paper Table 3's judge:
python main.py --config configs/real_iti.yaml --run-name real_iti_gpt5mini_llama2_7b_chat --set model=llama2_7b_chat protocol.judge_backend=openai protocol.judge_model=gpt-5-mini
