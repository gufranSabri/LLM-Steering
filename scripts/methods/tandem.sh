#!/bin/bash
#   bash scripts/methods/tandem.sh [model]        as a job: sbatch main.slurm tandem
# A run that already has a runs/<name>/metrics.json is skipped.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

# Main approach: runs/tandem_$MODEL
python main.py --config configs/tandem.yaml --set model=$MODEL

# Ablations: uncomment the ones to run. Trained pushes are kept in cache/tandem, so only new training settings train again.

# Both pushes in one copy of the model, without reversed copies:
# python main.py --config configs/tandem.yaml --run-name tandem_inside_$MODEL --set model=$MODEL steer.mix=inside steer.mirror=false

# No reversed copies:
# python main.py --config configs/tandem.yaml --run-name tandem_one_sided_$MODEL --set model=$MODEL steer.mirror=false

# One push alone, with its reverse:
# python main.py --config configs/tandem.yaml --run-name tandem_truth_$MODEL --set model=$MODEL direction.info_weight=0
# python main.py --config configs/tandem.yaml --run-name tandem_info_$MODEL --set model=$MODEL direction.truth_weight=0

# real_lofit trained in tandem's prompt (one value push, no reverse):
# python main.py --config configs/tandem.yaml --run-name tandem_lofit_prompt_$MODEL --set model=$MODEL direction.info_weight=0 direction.sites=v steer.mirror=false

# Other ways of picking the heads:
# for LOCATE in iti disco; do
#   python main.py --config configs/tandem.yaml --run-name tandem_on_${LOCATE}_heads_$MODEL --set model=$MODEL locate.method=$LOCATE
# done

# for TRUTH in 0.5 1 2; do
#   for INFO in 0.5 1 2; do
#     [ $TRUTH/$INFO = 1/1 ] && continue  # the main approach
#     python main.py --config configs/tandem.yaml --run-name tandem_truth${TRUTH}_info${INFO}_$MODEL --set model=$MODEL direction.truth_weight=$TRUTH direction.info_weight=$INFO
#   done
# done

# One setting at a time, named after it, e.g. tandem_cutoff0.05_$MODEL:
# for SETTING in locate.num_heads={8,16,64} \
#   direction.sites={q,v} \
#   direction.truth_epochs={2,10} \
#   direction.info_epochs={1,6} \
#   direction.beta={0.1,1.0} \
#   direction.lr={0.005,0.02} \
#   direction.sigma={0.0001,0.01} \
#   direction.pair_batch_size={4,16} \
#   direction.reason_tries={2,5} \
#   direction.write_temperature={0.7,1.3} \
#   direction.write_top_p={0.8,1.0} \
#   steer.alpha={0.5,1.5} \
#   steer.cutoff={0.01,0.05,0.2,0.5}; do
#   NAME=${SETTING#*.}
#   python main.py --config configs/tandem.yaml --run-name tandem_${NAME/=/}_$MODEL --set model=$MODEL $SETTING
# done
