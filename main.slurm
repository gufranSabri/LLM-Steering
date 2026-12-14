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
  exit 1
fi

# cd /project/6101771/ahmedubc/steer && PYTHONPATH=. python3 scripts/adhoc/real_ablations.py --folds 0 1


# export MODEL_CONFIG=configs/models/qwen2.5_7b_instruct.yaml

# bash scripts/run.sh iti iti_qwen_instruct
# bash scripts/run.sh real_iti real_iti_qwen_instruct_again
# bash scripts/run.sh real_lofit real_lofit_qwen_instruct

# Llama-2-7B: every step skips finished work (runs with a metrics.json, cached scores), so resubmitting resumes; reports in analysis/llama2_7b/.
export MODEL_CONFIG=configs/models/llama2_7b.yaml
ALIAS=llama2_7b

bash scripts/run.sh iti iti_llama2_7b
bash scripts/run.sh real_iti real_iti_llama2_7b
bash scripts/run.sh real_lofit real_lofit_llama2_7b

# Head sets to steer with: REAL with the paper's GRU, the shape ranking and its matched control, random.
python3 scripts/adhoc/real_ablations.py --folds 0 1
python3 scripts/adhoc/gru_vs_linear_heads.py --folds 0 1
python3 scripts/adhoc/real_autoregressive.py --folds 0 1
python3 scripts/adhoc/export_head_sets.py ar=real_autoregressive:AR shape=head_props:shape shapematched=head_props:shape_matched random

# A missing head set must skip the run: real_iti would otherwise train REAL's own ranking into that folder and steer with it.
steer_set() {
  local dir="cache/head_sets/$ALIAS/$1" run="$2"
  shift 2
  if compgen -G "$dir/*_fold_0_*.npy" >/dev/null && compgen -G "$dir/*_fold_1_*.npy" >/dev/null; then
    bash scripts/run.sh real_iti "$run" --set real_iti.head_sorted_dir="$dir" "$@"
  else
    echo "[main.slurm] no head set in $dir -- skipping $run" >&2
  fi
}

bash scripts/run.sh real_iti real_iti_released_llama2_7b --set real_iti.head_sorted_dir=src/real_common/released_head_sorted --set real_iti.ranking_model_name=llama2_7B
steer_set ar real_iti_ar_llama2_7b
steer_set shape real_iti_shape_llama2_7b --set real_iti.adaptive_strength=false
steer_set random real_iti_random_llama2_7b --set real_iti.adaptive_strength=false
steer_set shapematched real_iti_shapematched_llama2_7b --set real_iti.adaptive_strength=false

# The rest of the analyses; the head-set scripts rerun from cache so their reports include the steering runs above.
python3 scripts/adhoc/real_ablations.py --folds 0 1
python3 scripts/adhoc/gru_vs_linear_heads.py --folds 0 1
python3 scripts/adhoc/one_sided_heads.py --folds 0 1
python3 scripts/adhoc/one_sided_heads.py --codes --folds 0 1
python3 scripts/adhoc/real_autoregressive.py --folds 0 1
python3 scripts/adhoc/study_heads.py --folds 0 1
python3 scripts/adhoc/study_selection.py --folds 0 1 --parts A1 A2 B1
python3 scripts/adhoc/study_selection.py --folds 0 1 --parts B2 --sets real released iti ar shape random
python3 scripts/adhoc/flow_locate.py --folds 0 1
python3 scripts/adhoc/flow_locate.py --centre --folds 0 1
python3 scripts/adhoc/denoise_full_ranking.py --folds 0 1
python3 scripts/adhoc/contrastive_locate.py --folds 0 1
python3 scripts/adhoc/readability_bands.py --folds 0 1
