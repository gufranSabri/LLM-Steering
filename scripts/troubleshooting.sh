#!/bin/bash
# Interactive pipeline. Run command-by-command in an interactive SLURM
# terminal -- not meant to be executed as a whole.

# ── STEP 0: ALLOCATE (run ONE of these) ────────────────────────────────────

salloc --gpus-per-node=l40s:1 --cpus-per-task=24 --mem=24G --time=3:00:00 --account=aip-lsigal
# salloc --gpus-per-node=l40s:1 --cpus-per-task=24 --mem=24G --time=12:00:00 --account=aip-lsigal
# salloc --gpus-per-node=h100:1 --cpus-per-task=24 --mem=60G --time=1:00:00 --account=aip-lsigal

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

bash scripts/install.sh #--ollama #--bleurt

# ── STEP 2: RUN A METHOD ────────────────────────────────────────────────────

bash scripts/iti.sh iti

# ── ITI: sanity-check against the paper's own model/hyperparameters ────────
# configs/iti.yaml already has the paper's best K=48, alpha=15 -- only the
# model needs swapping to LLaMA-7B (what the paper actually tuned those on).

CACHE_DIR=cache/iti_llama7b \
DATASET_CONFIG=configs/datasets/truthfulqa/llama_7b.yaml \
bash scripts/iti.sh iti_llama7b

# ── ITI: alpha sweep on Llama-3.1-8B ────────────────────────────────────────
# alpha=15 (the paper's value) measured at ~7x the typical activation norm
# on Llama-3.1-8B and produced incoherent steered text -- sweep down to find
# a workable alpha for this model.

CACHE_DIR=cache/iti \
CONFIG=configs/iti_sweep_low_alpha.yaml \
bash scripts/iti.sh iti_sweep_alpha4   # alpha=4

CACHE_DIR=cache/iti \
CONFIG=configs/iti_sweep_mid_alpha.yaml \
bash scripts/iti.sh iti_sweep_alpha8   # alpha=8

# ── QKV-Lens: per-instance saliency-based LOCATE ───────────────────────────
# Same DIRECTION/STEER as ITI; LOCATE picks heads per test question via IG
# attribution through detectors/llama3.1_8b_truthfulqa/best.pt instead of
# ITI's global probe-trained heads. Needs llama3.1_8b (the detector's model).

bash scripts/qkv_lens.sh qkv_lens

# site_mode=qkv targets q_proj.output directly instead of o_proj.input:
CONFIG=configs/qkv_lens_qkv_mode.yaml \
bash scripts/qkv_lens.sh qkv_lens_qkv_mode

# ── Analysis: ITI global heads vs QKV-Lens per-instance heads agreement ────
# Reuses cache/iti/llama3.1_8b_tqa_mc2.npz (from the ITI run above) for the
# global set; runs QKV-Lens's locate live (o_proj mode) on a sample of test
# questions, reports mean Jaccard agreement. See src/analysis/head_agreement.py.

python3 -m src.analysis.head_agreement --run-name head_agreement --n-instances 50


CONFIG=configs/iti_mean_diff_locate.yaml bash scripts/iti.sh iti_mdl