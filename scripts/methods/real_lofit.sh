#!/bin/bash
#   bash scripts/methods/real_lofit.sh [model]        as a job: sbatch main.slurm real_lofit
# A run that already has a runs/<name>/metrics.json is skipped.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

# Main approach: runs/real_lofit_$MODEL
python main.py --config configs/real_lofit.yaml --set model=$MODEL

# Ablations: uncomment the ones to run.

# Other ways of picking the heads:
# for LOCATE in iti disco; do
#   python main.py --config configs/real_lofit.yaml --run-name ${LOCATE}_lofit_$MODEL --set model=$MODEL locate.method=$LOCATE
# done

# One setting at a time, named after it, e.g. real_lofit_num_heads16_$MODEL:
# for SETTING in locate.num_heads={8,16,64,96} \
#   direction.beta={0.1,0.25,1.0} \
#   direction.lr={0.001,0.005,0.02} \
#   direction.epochs={1,3,10} \
#   direction.batch_size={4,16} \
#   direction.sigma={0.0001,0.01} \
#   steer.alpha={0.5,1.5,2.0}; do
#   NAME=${SETTING#*.}
#   python main.py --config configs/real_lofit.yaml --run-name real_lofit_${NAME/=/}_$MODEL --set model=$MODEL $SETTING
# done
