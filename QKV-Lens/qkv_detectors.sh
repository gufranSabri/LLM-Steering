#!/bin/bash
# Extract, label, train, and test the QKV hallucination detector for the four
# target models on TruthfulQA: Llama-2-7b, Llama-3.1-8B-Instruct, Qwen2.5-7B,
# Qwen2.5-7B-Instruct (configs/truthfulqa/*.yaml). Full QKV field (not Q+K --
# the paper's own best-performing combo, see docs/paper_narrative/narrative.md
# representation-ablation table -- this run deliberately keeps V too) at
# n_segments = num_heads (num_kv_heads for Qwen's GQA; see src/config.py's
# CANONICAL_N_SEGMENTS and each config's own comment).
#
#   bash qkv_detectors.sh                  # extract + label + train + test, all 4 models
#   bash qkv_detectors.sh extract          # phase 1 only (GPU)
#   bash qkv_detectors.sh label            # phase 2 only (judge API, no GPU)
#   bash qkv_detectors.sh train            # phase 3 only
#   bash qkv_detectors.sh test             # phase 4 only
#   LABEL_MODE=ollama bash qkv_detectors.sh label   # local Ollama judge instead of the API
#   RERUN=1 bash qkv_detectors.sh train    # retrain even if results.json exists
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
    extract|label|train|test|all) ;;
    *) echo "usage: $0 [extract|label|train|test|all]"; exit 1 ;;
esac

DATASET=truthfulqa
MODELS=(
    llama2_7b
    llama3.1_8b_instruct
    qwen2.5_7b
    qwen2.5_7b_instruct
)
RERUN=${RERUN:-0}

run_extract() {
    for MODEL in "${MODELS[@]}"; do
        echo "========================================"
        echo "Extract | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" extract \
            --set extract.batch_size=8
    done
}

run_label() {
    if [[ "${LABEL_MODE:-api}" == "ollama" ]]; then
        bash scripts/ollama.sh serve || exit 1
    fi
    for MODEL in "${MODELS[@]}"; do
        echo "========================================"
        echo "Label | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" label --mode "${LABEL_MODE:-api}"
    done
    if [[ "${LABEL_MODE:-api}" == "ollama" ]]; then
        bash scripts/ollama.sh stop
    fi
}

run_train() {
    for MODEL in "${MODELS[@]}"; do
        RUN_NAME="${MODEL}_${DATASET}"
        if [[ "$RERUN" != "1" && -f "runs/${RUN_NAME}/results.json" ]]; then
            echo "  [skip] train runs/${RUN_NAME} (results.json already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Train | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" train --run-name "$RUN_NAME"
    done
}

run_test() {
    for MODEL in "${MODELS[@]}"; do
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
    extract) run_extract ;;
    label)   run_label ;;
    train)   run_train ;;
    test)    run_test ;;
    all)
        # run_extract
        # run_label
        run_train
        run_test
        ;;
esac
