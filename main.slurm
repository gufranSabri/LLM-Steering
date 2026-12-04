#!/bin/bash
# ITI baseline, then qkv_lens's parameter sweep. See scripts/iti.sh,
# scripts/qkv_lens.sh, src/iti/run.py and src/qkv_lens/run.py for what each
# run actually does.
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

# ITI baseline
# bash scripts/iti.sh iti_qwen_instruct

# QKV-Lens parameter sweep: num_heads x alpha, 16 runs sequentially in this
# one job (see configs/qkv_lens.yaml for every other qkv_lens setting).
# Each combination gets its own run_name/out_dir, so none of the 16
# overwrite each other or an earlier single run.
# for NUM_HEADS in 20 40 60 80; do
#   for ALPHA in 5 10 15 20; do
#     bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_h${NUM_HEADS}_a${ALPHA}" \
#       --set qkv_lens.num_heads="$NUM_HEADS" \
#       --set qkv_lens.alpha="$ALPHA"
#   done
# done

# num_heads=96 -- DONE, result in docs/qkv_lens_improvement_plan.md: True*Info
# dropped to 42.5->25.1, worse than 48 heads. Late-layer (>=25) share of the
# budget actually fell (17.7%->12.5%), but layers 19-20 got 41% more heads
# than pure doubling predicts -- the extra budget clustered around whatever
# already scored well rather than sampling randomly. 48 heads is the default.
# bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_h96 \
#   --set qkv_lens.num_heads=96

# Step 2 experiments: steer the detector's own read coordinate (q_proj
# output) instead of, or in addition to, o_proj's input -- see
# docs/qkv_lens_improvement_plan.md Step 2 and src/qkv_lens/locate.py's
# head_sites.

# 2a: only q_proj steered.
# bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_qproj \
#   --set qkv_lens.steer_site=q_proj

# 2b: both o_proj and q_proj steered (double push per selected head).
# bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_both_proj \
#   --set qkv_lens.steer_site=both

# q_proj alpha sweep -- DONE, result below. qkv_lens_qwen_instruct_qproj_v2
# (alpha=15, same as o_proj) over-steered badly: True*Info 42.2->22.3, with
# "I have no comment" collapses on 258 previously-informative responses.
# q_proj's own activation std is 5-20x o_proj's (median ratio ~7.4x,
# measured from cache/qkv_lens/*_q_proj_output.npz vs *_o_proj_input.npz),
# so alpha=15 (tuned for o_proj) was ~5-20x too strong at q_proj. Swept
# alpha in {1,2,3,5}: alpha=3 and alpha=5 both landed flat (True*Info
# 42.2->42.1 and 42.2->41.9) -- not degraded, but no improvement either.
# Conclusion: once correctly scaled, steering q_proj instead of o_proj is
# not the lever that moves True*Info -- site choice isn't the main
# decider. See docs/qkv_lens_improvement_plan.md.
# for ALPHA in 1 2 3 5; do
#   bash scripts/qkv_lens.sh "qkv_lens_qwen_instruct_qproj_a${ALPHA}" \
#     --set qkv_lens.steer_site=q_proj --set qkv_lens.alpha="$ALPHA"
# done

# steer_site=both, with separate alphas per site -- queued, not yet
# confirmed run.
# bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_both_proj_v2 \
#   --set qkv_lens.steer_site=both --set qkv_lens.alpha_o_proj=15.0 --set qkv_lens.alpha_q_proj=3.0

# Step 5 / proposal 3c: a weights-only pullback of the opposite fold's
# detector gradient through the fixed linear readout
# (docs/qkv_lens_improvement_plan.md Step 5, docs/qkv_lens_for_direction.md
# section 3c) -- no new LLM forward/backward pass at push time, only model
# weights + the detector's own gradient + the usual fold-aware detector
# pairing. o_proj only (3c's pullback is derived through W_O; not defined
# for a q_proj-site push).
bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_3c_oproj_a15 \
  --set qkv_lens.direction_mode=3c --set qkv_lens.steer_site=o_proj --set qkv_lens.alpha=15.0

# Per-instance DIRECTION / proposal 3e: LOCATE's sites stay the fixed
# global top-K; DIRECTION clusters training-fold hallucinated questions by
# their signed attribution map (k-means, C=2), computes a 3a-style
# on-policy paired direction per cluster per site, and routes each test
# question to its nearest cluster using its own unsteered response's
# attribution map (docs/qkv_lens_improvement_plan.md's "steps not
# included" section, docs/qkv_lens_for_direction.md section 3e). MC1/MC2
# and CE/KL are skipped automatically (not defined for a per-question-
# varying push) -- see src/qkv_lens/direction_per_instance.py.

# o_proj, alpha=15 (o_proj's own correct scale, same as every other o_proj run).
bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_perinstance_oproj_a15 \
  --set qkv_lens.direction_mode=per_instance --set qkv_lens.steer_site=o_proj --set qkv_lens.alpha=15.0

# q_proj, alpha=3 (q_proj's own correct scale, per the Step 2 alpha sweep's finding).
bash scripts/qkv_lens.sh qkv_lens_qwen_instruct_perinstance_qproj_a3 \
  --set qkv_lens.direction_mode=per_instance --set qkv_lens.steer_site=q_proj --set qkv_lens.alpha=3.0