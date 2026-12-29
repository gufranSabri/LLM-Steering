#!/bin/bash
# Full test of the students that start from the 1x push, trained with the loss on the next word: MLP, flow with the real path, and the
# repaired diffusion (refine), on all 817 questions, 2 folds. Llama-2 only; add qwen2.5_7b_instruct to MODELS for Qwen.
#
#   bash students.sh              # everything
#   bash students.sh --dry-run    # print the commands only
#
# Per model: train the three networks on both folds, then answer, score and judge with each. Results go to runs/<net>_word_<model>/.
# Whatever is finished is skipped: after a crash, start it again.
# cd "$(dirname "$0")" || exit 1
# source .venv/bin/activate || exit 1

MODELS="llama2_7b_chat"
NETS="mlp flow refine"
# Models and dataset are on disk already; Hugging Face rate limits would stop a run.
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "${1:-}" = "--dry-run" ] && DRY=1
FAILED=()

run() {  # run <name> <command...>
  local name=$1; shift
  if [ -n "${DRY:-}" ]; then echo "$*"; return; fi
  echo; echo "=== $(date '+%F %T')  $name"
  "$@" || { FAILED+=("$name"); echo "!!! $name failed"; return 1; }
}

for M in $MODELS; do
  # The same settings for training and testing, or main.py would not find the networks.
  SET=(model=$M steer.method=student steer.base=pushed steer.new_questions=3000 steer.epochs=8 steer.steps=4 steer.record_batch_size=5 steer.word_weight=0.3 steer.micro_batch_size=256)
  [ $M = qwen2.5_7b_instruct ] && SET+=(steer.micro_batch_size=128)  # its vocabulary is 5 times larger
  # Without the networks main.py would train them itself and fill the disk.
  run "train_$M" python scripts/train_students.py --nets $NETS --only flow:steer.path=true --set "${SET[@]}" || continue
  for NET in $NETS; do
    OWN=(); [ $NET = flow ] && OWN=(steer.path=true)
    run "${NET}_word_$M" python main.py --config configs/push_decomp.yaml --run-name "${NET}_word_$M" --set "${SET[@]}" steer.net=$NET "${OWN[@]}"
  done
done

[ -n "${DRY:-}" ] && exit
python scripts/collect_results.py --substring _word_
if [ ${#FAILED[@]} -gt 0 ]; then
  echo; echo "FAILED: ${FAILED[*]}"; echo "Run this script again to retry only these."; exit 1
fi
echo; echo "=== $(date '+%F %T')  ALL DONE"
