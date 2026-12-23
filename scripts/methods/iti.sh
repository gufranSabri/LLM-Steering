#!/bin/bash
#   bash scripts/methods/iti.sh [model]        as a job: sbatch main.slurm iti
# A run that already has a runs/<name>/metrics.json is skipped.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

# Main approach: runs/iti_$MODEL
python main.py --config configs/iti.yaml --set model=$MODEL

# Ablations: uncomment the ones to run.

# for K in 16 32 48 64 96; do
#   for ALPHA in 5 10 15 20; do
#     [ $K/$ALPHA = 48/15 ] && continue  # the main approach
#     python main.py --config configs/iti.yaml --run-name iti_k${K}_a${ALPHA}_$MODEL --set model=$MODEL locate.num_heads=$K steer.alpha=$ALPHA
#   done
# done

# Each head's push scaled by its probe accuracy:
# python main.py --config configs/iti.yaml --run-name iti_adaptive_$MODEL --set model=$MODEL direction.adaptive_strength=true

# Probes trained on half of the data, as in REAL's release:
# python main.py --config configs/iti.yaml --run-name iti_half_$MODEL --set model=$MODEL protocol.probe_data_fraction=0.5
