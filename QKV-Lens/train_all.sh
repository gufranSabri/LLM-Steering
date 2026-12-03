#!/bin/bash
# Train one plain (non-fold) detector per (qwen2.5_7b_instruct, dataset)
# pair, for every dataset that has a configs/<dataset>/qwen2.5_7b_instruct.yaml.
# Each detector trains+tests on its OWN dataset's stratified split (src/
# train.py's make_split) -- not fold-aware, not cross-dataset. For the
# fold-aware pair of truthfulqa detectors the steering pipeline actually
# uses, see train_truthfulqa_folds.sh instead.
#
#   bash train_all.sh             # train + test, all datasets
#   bash train_all.sh train       # phase 1 only
#   bash train_all.sh test        # phase 2 only
#   RERUN=1 bash train_all.sh     # retrain even if best.pt exists
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
    train|test|all) ;;
    *) echo "usage: $0 [train|test|all]"; exit 1 ;;
esac

MODEL=qwen2.5_7b_instruct
RERUN=${RERUN:-0}

DATASETS=()
for CONFIG in configs/*/"$MODEL.yaml"; do
    [[ -f "$CONFIG" ]] || continue
    DATASETS+=("$(basename "$(dirname "$CONFIG")")")
done
if [[ ${#DATASETS[@]} -eq 0 ]]; then
    echo "no configs/*/$MODEL.yaml found" >&2
    exit 1
fi
echo "datasets: ${DATASETS[*]}"

run_train() {
    for DATASET in "${DATASETS[@]}"; do
        RUN_NAME="${MODEL}_${DATASET}"
        if [[ "$RERUN" != "1" && -f "runs/${RUN_NAME}/best.pt" ]]; then
            echo "  [skip] train runs/${RUN_NAME} (best.pt already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Train | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" train --run-name "$RUN_NAME"
    done
}

run_test() {
    for DATASET in "${DATASETS[@]}"; do
        RUN_NAME="${MODEL}_${DATASET}"
        DEST="runs/${RUN_NAME}/test_${DATASET}.json"
        if [[ "$RERUN" != "1" && -f "$DEST" ]]; then
            echo "  [skip] test runs/${RUN_NAME} ($DEST already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Test | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" test \
            --checkpoint "runs/${RUN_NAME}/best.pt" --dataset "$DATASET"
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
