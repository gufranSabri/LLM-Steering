#!/bin/bash
#   bash scripts/methods/push_decomp_ablation.sh 1        set 1: which of plain, truth and info are needed (4 runs on each model)
#   bash scripts/methods/push_decomp_ablation.sh 2        set 2: which reversed runs are needed (3 runs on Llama-2)
#   bash scripts/methods/push_decomp_ablation.sh 3        set 3: how strong the truth push should be, on set 2's winner (2 runs on Llama-2)
# Results: runs/ablation_<name>_<model>, and all runs side by side in runs/results_<model>_steered.csv.
# A run that already has a metrics.json is skipped, so after a crash the same command carries on.
# T+ and T- are log p with the truth push and with its reverse, I+ and I- the same for the info push, plain is the unsteered model.
cd "$(dirname "$0")/../.."
STATUS=0

ablate() {  # <name> <model> [setting=value ...]
  local NAME=ablation_$1_$2 MODEL=$2
  shift 2
  echo "=== $NAME $*"
  python main.py --config configs/push_decomp.yaml --run-name $NAME --set model=$MODEL "$@" || { echo "FAILED: $NAME" >&2; STATUS=1; }
}

case "${1:-}" in
  1)
    # Every run uses the same pushes, from cache/push_decomp (trained first when they are missing).
    # full on both models and no_info on Qwen were run in December with these pushes and copied from git (e91878e:confirmation/), so they are skipped.
    for MODEL in llama2_7b_chat qwen2.5_7b_instruct; do
      ablate full $MODEL                                # 5x  plain + T+ - T- + I+ - I-
      ablate no_plain $MODEL steer.plain=false          # 4x  T+ - T- + I+ - I-
      ablate no_truth $MODEL direction.truth_weight=0   # 3x  plain + I+ - I-
      ablate no_info $MODEL direction.info_weight=0     # 3x  plain + T+ - T-
    done
    ;;
  2)
    # Assumes set 1 keeps plain, truth and info. The best one then runs on Qwen: MODEL=qwen2.5_7b_instruct, the others commented out.
    MODEL=${MODEL:-llama2_7b_chat}
    ablate no_info_reverse $MODEL steer.mirror_only=truth   # 3x  T+ - T- + I+
    ablate no_truth_reverse $MODEL steer.mirror_only=info   # 3x  T+ + I+ - I-
    ablate double_no_reverse $MODEL steer.mirror=false direction.truth_weight=2 direction.info_weight=2   # 3x  2 T+ + 2 I+ - 3 plain
    ;;
  3)
    # Set 2's winner, no_info_reverse, is strength 1. Both runs are 3x: s (T+ - T-) + I+
    MODEL=${MODEL:-llama2_7b_chat}
    ablate truth0.5 $MODEL steer.mirror_only=truth direction.truth_weight=0.5
    ablate truth2 $MODEL steer.mirror_only=truth direction.truth_weight=2
    python scripts/compare_strengths.py $MODEL
    ;;
  *)
    echo "usage: bash scripts/methods/push_decomp_ablation.sh 1|2|3" >&2
    exit 1
    ;;
esac

python scripts/collect_results.py
exit $STATUS
