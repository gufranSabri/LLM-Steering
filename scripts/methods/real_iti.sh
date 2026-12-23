#!/bin/bash
#   bash scripts/methods/real_iti.sh [model]        as a job: sbatch main.slurm real_iti
# A run that already has a runs/<name>/metrics.json is skipped.
cd "$(dirname "$0")/../.."
MODEL=${1:-llama2_7b_chat}

# Main approach: runs/real_iti_$MODEL
python main.py --config configs/real_iti.yaml --set model=$MODEL

# Ablations: uncomment the ones to run.

# for K in 16 32 48 64 96; do
#   for ALPHA in 5 10 15 20; do
#     for ADAPTIVE in true false; do
#       [ $K/$ALPHA/$ADAPTIVE = 48/15/true ] && continue  # the main approach
#       python main.py --config configs/real_iti.yaml --run-name real_iti_k${K}_a${ALPHA}_adaptive_${ADAPTIVE}_$MODEL --set model=$MODEL locate.num_heads=$K steer.alpha=$ALPHA direction.adaptive_strength=$ADAPTIVE
#     done
#   done
# done

# Head scores trained here instead of REAL's released ones (32/8 are the released settings):
# for CODEBOOK in 16 32 64; do
#   for UNITS in 4 8 16; do
#     python main.py --config configs/real_iti.yaml --run-name real_iti_codebook${CODEBOOK}_units${UNITS}_$MODEL --set model=$MODEL locate.released=false locate.codebook=$CODEBOOK locate.units=$UNITS
#   done
# done
