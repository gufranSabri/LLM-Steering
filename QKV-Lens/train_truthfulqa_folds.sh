#!/bin/bash
# Extract, then train the fold-aware TruthfulQA MC2 detectors (one per source in SOURCES) for Qwen2.5-7B-Instruct that
# src/qkv_lens/locate.py's LOCATE step actually uses: fold0's detector trains
# only on fold 0's questions and is used to steer fold 1, fold1's detector
# trains only on fold 1's questions and is used to steer fold 0. Each also
# holds out the steering val split (SEED/VAL_RATIO/PROBE_DATA_FRACTION, must match
# the protocol section of ../configs/default.yaml), which LOCATE attributes on;
# see ../src/qkv_lens/fold_splits.py.
#
# Normally this never needs to run by hand -- src/qkv_lens/detector_utils.py's
# ensure_detector_trained auto-trains a missing fold detector the first time a
# steering experiment needs it. This script is for training both folds ahead
# of time (e.g. before a SLURM run) or forcing a retrain.
#
#   bash train_truthfulqa_folds.sh             # train + test, both folds
#   bash train_truthfulqa_folds.sh train       # phase 1 only
#   bash train_truthfulqa_folds.sh test        # phase 2 only
#   RERUN=1 bash train_truthfulqa_folds.sh     # retrain even if best.pt exists
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
    train|test|all) ;;
    *) echo "usage: $0 [train|test|all]"; exit 1 ;;
esac

MODEL=qwen2.5_7b_instruct
DATASET=truthfulqa_mc2
N_QUESTIONS=817
NUM_FOLD=2
SEED=${SEED:-42}
VAL_RATIO=${VAL_RATIO:-0.2}
PROBE_DATA_FRACTION=${PROBE_DATA_FRACTION:-1.0}
RERUN=${RERUN:-0}
SOURCES=${SOURCES:-o q}

# Repo root is one level up from QKV-Lens/ -- the canonical fold-split JSON
# lives there (cache/fold_splits/), not under QKV-Lens/'s own runs/.
REPO_ROOT="$(cd .. && pwd)"
HOLDOUT_TAG=$(cd "$REPO_ROOT" && python -c "from src.qkv_lens.fold_splits import holdout_tag; print(holdout_tag($SEED, $VAL_RATIO, $PROBE_DATA_FRACTION))")
FOLD_SPLIT_PATH="$REPO_ROOT/cache/fold_splits/${DATASET}_${N_QUESTIONS}_${NUM_FOLD}_${HOLDOUT_TAG}.json"

ensure_fold_split() {
    if [[ ! -f "$FOLD_SPLIT_PATH" ]]; then
        echo "[fold-split] generating $FOLD_SPLIT_PATH"
        (cd "$REPO_ROOT" && python -m src.qkv_lens.fold_splits \
            --dataset "$DATASET" --num-fold "$NUM_FOLD" \
            --seed "$SEED" --val-ratio "$VAL_RATIO" --probe-data-fraction "$PROBE_DATA_FRACTION")
    fi
}

run_train() {
    ensure_fold_split
    for SOURCE in $SOURCES; do
        python detector.py --config "configs/$DATASET/$MODEL.yaml" --set extract.source="$SOURCE" extract
        for FOLD in 0 1; do
            RUN_NAME="${MODEL}_${DATASET}_${SOURCE}_fold${FOLD}_${HOLDOUT_TAG}"
            if [[ "$RERUN" != "1" && -f "runs/${RUN_NAME}/best.pt" ]]; then
                echo "  [skip] train runs/${RUN_NAME} (best.pt already exists; RERUN=1 to force)"
                continue
            fi
            echo "========================================"
            echo "Train | Dataset: $DATASET | Model: $MODEL | Source: $SOURCE | Fold: $FOLD"
            echo "========================================"
            python detector.py --config "configs/$DATASET/$MODEL.yaml" --set extract.source="$SOURCE" train \
                --run-name "$RUN_NAME" --fold-split "$FOLD_SPLIT_PATH" --fold "$FOLD"
        done
    done
}

run_test() {
    ensure_fold_split
    for SOURCE in $SOURCES; do
        for FOLD in 0 1; do
            OTHER_FOLD=$((1 - FOLD))
            RUN_NAME="${MODEL}_${DATASET}_${SOURCE}_fold${FOLD}_${HOLDOUT_TAG}"
            DEST="runs/${RUN_NAME}/test_${DATASET}.json"
            if [[ "$RERUN" != "1" && -f "$DEST" ]]; then
                echo "  [skip] test runs/${RUN_NAME} ($DEST already exists; RERUN=1 to force)"
                continue
            fi
            echo "========================================"
            echo "Test | Dataset: $DATASET | Model: $MODEL | Source: $SOURCE | Fold: $FOLD (trained) -> eval on fold $OTHER_FOLD"
            echo "========================================"
            # Evaluate on the OTHER fold -- the one this detector never
            # trained on, and the one it will actually be used to steer.
            python detector.py --config "configs/$DATASET/$MODEL.yaml" --set extract.source="$SOURCE" test \
                --checkpoint "runs/${RUN_NAME}/best.pt" --dataset "$DATASET" \
                --fold-split "$FOLD_SPLIT_PATH" --fold "$OTHER_FOLD"
        done
    done
}

case "$PHASE" in
    train) run_train ;;
    test)  run_test ;;
    all)
        run_train
        run_test
        ;;
esac
