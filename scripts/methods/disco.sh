#!/bin/bash
#   bash scripts/methods/disco.sh [model]        as a job: sbatch main.slurm disco
# A run that already has a runs/<name>/metrics.json is skipped.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

# Main approach, queries and values: runs/disco_qv_$MODEL
python main.py --config configs/disco.yaml --run-name disco_qv_$MODEL --set model=$MODEL

# Ablations: uncomment the ones to run. Validation answers and verdicts are cached, so the sites share one tuning pass.

# for SITES in qv q v; do
#   for BY in true_info hallucination; do
#     [ $SITES/$BY = qv/true_info ] && continue  # the main approach
#     NAME=disco_$SITES; [ $BY = hallucination ] && NAME+=_by_hallucination
#     python main.py --config configs/disco.yaml --run-name ${NAME}_$MODEL --set model=$MODEL direction.sites=$SITES tune.by=$BY
#   done
# done

# for STEPS in 1 5 20; do
#   python main.py --config configs/disco.yaml --run-name disco_qv_steps${STEPS}_$MODEL --set model=$MODEL tune.pair_steps=$STEPS
# done

# A fixed number of heads and strength instead of tuning:
# for K in 48 280 512 1024; do
#   for ALPHA in 0.5 1 2 4; do
#     python main.py --config configs/disco.yaml --run-name disco_qv_k${K}_a${ALPHA}_$MODEL --set model=$MODEL tune=null locate.num_heads=$K steer.alpha=$ALPHA
#   done
# done
