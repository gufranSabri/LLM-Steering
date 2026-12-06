#!/bin/bash
# ITI baseline (this repo's own port), REAL_ICLR (vendored, their own ITI + REAL), then qkv_lens
# with per-instance DIRECTION (proposal 3e) and its dc x lc sweep -- all one submission, each
# run analyzed with the same whole-method diagnostics (scripts/adhoc/analyze_single_run.py /
# analyze_perinstance_sweep.py) so every method in this investigation is checked the same way.
# See scripts/iti.sh, scripts/real.sh, scripts/qkv_lens.sh, src/iti/run.py, src/qkv_lens/run.py.
# Superseded sweep history (mass_mean, 3c, q_proj/both, num_heads/alpha sweeps) is in legacy/main.slurm.history.
#SBATCH --job-name=iti_qkv_lens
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

bash scripts/install.sh --ollama #--bleurt

if ! python -c "
import sys, torch
ok = torch.cuda.is_available()
print('CUDA:', ok, '|', torch.cuda.get_device_name() if ok else 'NONE')
sys.exit(0 if ok else 1)
"; then
  echo "FATAL: no usable CUDA GPU on this node ($(hostname)) -- aborting before running anything on CPU." >&2
  exit 1
fi

export DATASET_CONFIG=configs/datasets/truthfulqa/qwen2.5_7b_instruct.yaml

# ITI baseline (this repo's own port) + the same whole-method diagnostics every other run here gets.
bash scripts/iti.sh iti_qwen_instruct
python3 scripts/adhoc/analyze_single_run.py --run-name iti_qwen_instruct

# REAL_ICLR, vendored as-is (MIT) under REAL_ICLR/ -- see scripts/real.sh's own header comment
# for what's faithfully reproduced (their head-selection/steering code, unmodified) vs. patched
# (one unsteered-baseline call their own validate_2fold.py never makes) vs. substituted (their
# dead GPT-judge code, replaced with this repo's own judge so True/Info/hallucination is
# comparable across every run in this investigation). Runs their own --method REAL (the paper's
# contribution) and --method iti (their own ITI implementation, a second ITI data point
# independent of this repo's src/iti/ port) for cross-checking.
bash scripts/real.sh real_qwen_instruct_baseline --method REAL
bash scripts/real.sh real_qwen_instruct_iti_crosscheck --method iti

# qkv_lens, per-instance DIRECTION (proposal 3e), o_proj, alpha=15 -- see docs/qkv_lens_for_direction.md section 3e.
bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_perinstance_oproj_a15
python3 scripts/adhoc/analyze_single_run.py --run-name qkv_lens_qwen_instruct_perinstance_oproj_a15

# --- Sweep, 3 sequential steps -- run one step, read runs/*/metrics.json, fill in the next step's
# _BEST value(s), uncomment it, resubmit. See docs/qkv_lens_for_direction.md section 3e and
# docs/locate_overlap_analysis.md.

# Step 1: direction_n_clusters x locate_n_clusters, full nested grid, 1-4 each (16 runs; dc=2/lc=1 is the
# baseline run above). alpha/num_heads/pools stay at their defaults throughout this step.
for DC in 1 2 3 4; do
  for LC in 1 2 3 4; do
    bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC}_lc${LC}" \
      --set qkv_lens.direction_n_clusters="$DC" --set qkv_lens.locate_n_clusters="$LC"
  done
done

# Sweep-wide diagnostics (inertness, flip symmetry, fold-sign agreement, True/Info/length
# split, LOCATE cluster overlap, dead-site layer distribution) across every qkv_lens dc x lc
# run completed so far, written to analysis/perinstance_sweep/.
python3 scripts/adhoc/analyze_perinstance_sweep.py

# Step 2: locate_token_pool x locate_example_pool, full nested grid, at the best direction_n_clusters /
# locate_n_clusters from Step 1 (mean/mean is that same config, already covered by Step 1 -- no rerun).
# Fill in DC_BEST / LC_BEST, uncomment, resubmit.
# DC_BEST=2
# LC_BEST=1
# for TOKEN_POOL in mean max; do
#   for EXAMPLE_POOL in mean max; do
#     if [[ "$TOKEN_POOL" == mean && "$EXAMPLE_POOL" == mean ]]; then continue; fi
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_tp${TOKEN_POOL}_ep${EXAMPLE_POOL}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL"
#   done
# done

# Step 3: alpha x num_heads, at the best direction_n_clusters / locate_n_clusters / pools from Steps 1-2.
# Fill in DC_BEST / LC_BEST / TOKEN_POOL_BEST / EXAMPLE_POOL_BEST, uncomment, resubmit.
# DC_BEST=2
# LC_BEST=1
# TOKEN_POOL_BEST=mean
# EXAMPLE_POOL_BEST=mean
# for ALPHA in 10 15 20; do
#   for NUM_HEADS in 24 48 96; do
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_perinstance_dc${DC_BEST}_lc${LC_BEST}_a${ALPHA}_h${NUM_HEADS}" \
#       --set qkv_lens.direction_n_clusters="$DC_BEST" --set qkv_lens.locate_n_clusters="$LC_BEST" \
#       --set qkv_lens.locate_token_pool="$TOKEN_POOL_BEST" --set qkv_lens.locate_example_pool="$EXAMPLE_POOL_BEST" \
#       --set qkv_lens.alpha="$ALPHA" --set qkv_lens.num_heads="$NUM_HEADS"
#   done
# done
