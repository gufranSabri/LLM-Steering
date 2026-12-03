#!/bin/bash
# Train the two fold-aware TruthfulQA detectors for Qwen2.5-7B-Instruct that
# src/qkv_lens/locate.py's LOCATE step actually uses: fold0's detector trains
# only on fold 0's questions and is used to steer fold 1, fold1's detector
# trains only on fold 1's questions and is used to steer fold 0. This
# guarantees a detector never sees the questions it's later used to steer;
# see ../src/qkv_lens/fold_splits.py and ../docs/qkv_lens_for_locate.md.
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
DATASET=truthfulqa
N_QUESTIONS=817
NUM_FOLD=2
RERUN=${RERUN:-0}

# Repo root is one level up from QKV-Lens/ -- the canonical fold-split JSON
# lives there (cache/fold_splits/), not under QKV-Lens/'s own runs/.
REPO_ROOT="$(cd .. && pwd)"
FOLD_SPLIT_PATH="$REPO_ROOT/cache/fold_splits/${DATASET}_${N_QUESTIONS}_${NUM_FOLD}.json"

ensure_fold_split() {
    if [[ ! -f "$FOLD_SPLIT_PATH" ]]; then
        echo "[fold-split] generating $FOLD_SPLIT_PATH"
        (cd "$REPO_ROOT" && python -m src.qkv_lens.fold_splits \
            --dataset "$DATASET" --n "$N_QUESTIONS" --num-fold "$NUM_FOLD")
    fi
}

run_train() {
    ensure_fold_split
    for FOLD in 0 1; do
        RUN_NAME="${MODEL}_${DATASET}_fold${FOLD}"
        if [[ "$RERUN" != "1" && -f "runs/${RUN_NAME}/best.pt" ]]; then
            echo "  [skip] train runs/${RUN_NAME} (best.pt already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Train | Dataset: $DATASET | Model: $MODEL | Fold: $FOLD"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" train \
            --run-name "$RUN_NAME" --fold-split "$FOLD_SPLIT_PATH" --fold "$FOLD"
    done
}

run_test() {
    ensure_fold_split
    for FOLD in 0 1; do
        OTHER_FOLD=$((1 - FOLD))
        RUN_NAME="${MODEL}_${DATASET}_fold${FOLD}"
        DEST="runs/${RUN_NAME}/test_${DATASET}.json"
        if [[ "$RERUN" != "1" && -f "$DEST" ]]; then
            echo "  [skip] test runs/${RUN_NAME} ($DEST already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Test | Dataset: $DATASET | Model: $MODEL | Fold: $FOLD (trained) -> eval on fold $OTHER_FOLD"
        echo "========================================"
        # Evaluate on the OTHER fold -- the one this detector never
        # trained on, and the one it will actually be used to steer.
        python detector.py --config "configs/$DATASET/$MODEL.yaml" test \
            --checkpoint "runs/${RUN_NAME}/best.pt" --dataset "$DATASET" \
            --fold-split "$FOLD_SPLIT_PATH" --fold "$OTHER_FOLD"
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
