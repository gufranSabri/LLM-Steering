#!/bin/bash
#   bash scripts/methods/parity_steering.sh [model]        as a job: sbatch --mem=64G main.slurm parity_steering
# A run that already has a runs/<name>/metrics.json is skipped.
# The first run trains the networks: roughly 2 to 3 hours per fold on an A40, and about 22 GB of disk in cache/student/ until the fold is done.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

MEMORY=()
[[ $MODEL == qwen* ]] && MEMORY=(steer.micro_batch_size=128)  # its vocabulary is 5 times larger; does not change the result

# Main approach: runs/parity_steering_$MODEL
python main.py --config configs/parity_steering.yaml --set model=$MODEL "${MEMORY[@]}" || exit 1

# Ablations: uncomment the ones to run. Each one trains its own networks.

# Without the loss on the next word:
# python main.py --config configs/parity_steering.yaml --run-name parity_steering_no_word_loss_$MODEL --set model=$MODEL steer.word_weight=0 "${MEMORY[@]}"

# Real training questions only:
# python main.py --config configs/parity_steering.yaml --run-name parity_steering_real_questions_$MODEL --set model=$MODEL steer.new_questions=0 "${MEMORY[@]}"

# Imitate the old 5-run teacher, plain + T+ - T- + I+ - I-:
# python main.py --config configs/parity_steering.yaml --run-name parity_steering_five_runs_$MODEL --set model=$MODEL steer.mirror_only=null "${MEMORY[@]}"

# The networks read the final state only:
# python main.py --config configs/parity_steering.yaml --run-name parity_steering_no_heads_$MODEL --set model=$MODEL steer.heads=false "${MEMORY[@]}"

python scripts/collect_results.py
