#!/bin/bash
# Is push_decomp better than real_lofit, and which parts of it are needed? 8 runs, then the verdict (scripts/verdict.py):
# both methods on both models, then four simpler versions of push_decomp on Llama-2.
#
#   bash confirmation.sh             # activate the venv first, see setup.txt
#   bash confirmation.sh --dry-run   # print the runs only
#
# Results go to confirmation/. Finished runs are skipped: after a crash, start it again.
#
# Optional, later:
#   bash confirmation.sh reverse       # 2 runs, Llama-2: push_decomp without the reversed pushes, real_lofit with one
#   bash confirmation.sh seeds         # 8 runs: both methods on both models with two more training seeds
#   bash confirmation.sh evalprompt    # 4 runs: both methods trained in the evaluation's prompt
cd "$(dirname "$0")" || exit 1

MODELS="llama2_7b_chat qwen2.5_7b_instruct"
OUT=confirmation
LOFIT="direction.prompt=lofit"   # train push_decomp in real_lofit's prompt
PART=main
FAILED=()
for arg in "$@"; do
  case $arg in
    --dry-run) DRY=1 ;;
    reverse|seeds|evalprompt) PART=$arg ;;
    *) echo "unknown argument: $arg"; exit 1 ;;
  esac
done
# Read the models and the dataset from disk (setup.txt downloads them): Hugging Face rate limits repeated requests, which stops a run.
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {  # run <config> <name> <model> [settings]
  local config=$1 name=$2_$3 model=$3
  shift 3
  local cmd=(python main.py --config "configs/$config.yaml" --run-name "$name" --set "model=$model" "runs_root=$OUT" "protocol.evals=hallucination,truth_info,info_lenient" "$@")
  if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; return; fi
  echo; echo "=== $(date '+%F %T')  $name"
  "${cmd[@]}" || { FAILED+=("$name"); echo "!!! $name failed, going on with the next run"; }
}

case $PART in
  main)  # Same heads, training prompt, training precision, evaluation and judge; only the method differs.
    for M in $MODELS; do
      run real_lofit  real_lofit  $M
      run push_decomp push_decomp $M $LOFIT
    done
    M=llama2_7b_chat
    run push_decomp truth_only         $M $LOFIT direction.info_weight=0
    run push_decomp info_only          $M $LOFIT direction.truth_weight=0
    run push_decomp joined_reverse     $M $LOFIT direction.joined=true
    run push_decomp joined             $M $LOFIT direction.joined=true steer.mirror=false ;;
  reverse)
    M=llama2_7b_chat
    run push_decomp no_reverse         $M $LOFIT steer.mirror=false
    run real_lofit  real_lofit_reverse $M steer.method=mixture ;;
  seeds)
    for SEED in 43 44; do
      for M in $MODELS; do
        run real_lofit  real_lofit_seed$SEED  $M direction.seed=$SEED
        run push_decomp push_decomp_seed$SEED $M $LOFIT direction.seed=$SEED
      done
    done ;;
  evalprompt)  # In bf16; real_lofit is one push on the values, without a reverse.
    for M in $MODELS; do
      run push_decomp real_lofit_evalprompt  $M direction.info_weight=0 direction.sites=v steer.mirror=false
      run push_decomp push_decomp_evalprompt $M
    done ;;
esac

[ -n "${DRY:-}" ] && exit
python scripts/verdict.py --runs "$OUT" | tee "$OUT/verdict.txt"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo; echo "FAILED: ${FAILED[*]}"; echo "Run this script again to retry only these."; exit 1
fi
