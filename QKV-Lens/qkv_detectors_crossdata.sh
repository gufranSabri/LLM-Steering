#!/bin/bash
# Cross-dataset generalization diagnostic for the QKV hallucination
# detector: does training on a DIFFERENT QA dataset (TriviaQA, CoQA, or
# both combined) produce a detector that generalizes to TruthfulQA better
# than one trained on TruthfulQA itself?
#
# Context: a TruthfulQA-trained detector shows a big train/test
# generalization gap (val AUROC ~0.88 within-fold vs ~0.68 cross-fold, see
# detectors/{model}_truthfulqa_fold*/results.json vs test_truthfulqa.json)
# -- weak enough that its Integrated Gradients attribution is a shaky
# signal for qkv_lens's LOCATE (src/qkv_lens/locate.py). This script trains
# three candidate detectors (triviaqa, coqa, triviaqa+coqa combined) and
# evaluates ALL of them, plus the existing truthfulqa-trained ones, on the
# SAME held-out TruthfulQA question slice -- a reference split this script
# generates once (NOT the fold-split scheme; a plain stratified 75/25
# split of all 817 questions), so every candidate's AUROC is directly
# comparable. Pick whichever generalizes best; this does NOT wire anything
# into the fold-aware steering pipeline on its own -- that's a follow-up
# once a winner is picked.
#
#   bash qkv_detectors_crossdata.sh                 # extract+label+train+test all 3 combos
#   bash qkv_detectors_crossdata.sh extract         # phase 1 only (GPU) -- triviaqa + coqa
#   bash qkv_detectors_crossdata.sh label           # phase 2 only (judge API, no GPU)
#   bash qkv_detectors_crossdata.sh train            # phase 3 only
#   bash qkv_detectors_crossdata.sh test             # phase 4 only, against the reference TruthfulQA split
#   LABEL_MODE=ollama bash qkv_detectors_crossdata.sh label
#   RERUN=1 bash qkv_detectors_crossdata.sh train
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
    extract|label|train|test|all) ;;
    *) echo "usage: $0 [extract|label|train|test|all]"; exit 1 ;;
esac

MODEL=qwen2.5_7b_instruct
TARGET_DATASET=truthfulqa
SOURCE_DATASETS=(triviaqa coqa)
RERUN=${RERUN:-0}

REFERENCE_SPLIT="runs/_reference_splits/${TARGET_DATASET}_${MODEL}_split.json"

ensure_reference_split() {
    if [[ ! -f "$REFERENCE_SPLIT" ]]; then
        echo "[reference-split] generating $REFERENCE_SPLIT"
        python scripts/make_reference_split.py \
            --config "configs/$TARGET_DATASET/$MODEL.yaml" --out "$REFERENCE_SPLIT"
    fi
}

run_extract() {
    for DATASET in "${SOURCE_DATASETS[@]}"; do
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
    for DATASET in "${SOURCE_DATASETS[@]}"; do
        echo "========================================"
        echo "Label | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" label --mode "${LABEL_MODE:-api}"
    done
    if [[ "${LABEL_MODE:-api}" == "ollama" ]]; then
        bash scripts/ollama.sh stop
    fi
}

# Each combo: (run-name suffix, train.py args to select the source(s)).
# The combined run trains on BOTH sources at once (CombinedQKVFieldDataset,
# src/train.py's --datasets) -- its own run-name/config still needs ONE
# config file for extract.n_segments etc, which is identical across
# triviaqa/coqa for the same model, so either source's config works.
run_train() {
    ensure_reference_split
    for DATASET in "${SOURCE_DATASETS[@]}"; do
        RUN_NAME="${MODEL}_${DATASET}_crossdata"
        if [[ "$RERUN" != "1" && -f "runs/${RUN_NAME}/best.pt" ]]; then
            echo "  [skip] train runs/${RUN_NAME} (best.pt already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Train | Dataset: $DATASET (-> eval on $TARGET_DATASET) | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" train --run-name "$RUN_NAME"
    done

    COMBINED_RUN_NAME="${MODEL}_$(IFS=+; echo "${SOURCE_DATASETS[*]}")_crossdata"
    if [[ "$RERUN" != "1" && -f "runs/${COMBINED_RUN_NAME}/best.pt" ]]; then
        echo "  [skip] train runs/${COMBINED_RUN_NAME} (best.pt already exists; RERUN=1 to force)"
    else
        echo "========================================"
        echo "Train | Dataset: ${SOURCE_DATASETS[*]} COMBINED (-> eval on $TARGET_DATASET) | Model: $MODEL"
        echo "========================================"
        DATASETS_CSV=$(IFS=,; echo "${SOURCE_DATASETS[*]}")
        python detector.py --config "configs/${SOURCE_DATASETS[0]}/$MODEL.yaml" train \
            --run-name "$COMBINED_RUN_NAME" --datasets "$DATASETS_CSV"
    fi
}

run_test() {
    ensure_reference_split
    ALL_RUN_NAMES=()
    for DATASET in "${SOURCE_DATASETS[@]}"; do
        ALL_RUN_NAMES+=("${MODEL}_${DATASET}_crossdata")
    done
    ALL_RUN_NAMES+=("${MODEL}_$(IFS=+; echo "${SOURCE_DATASETS[*]}")_crossdata")

    for RUN_NAME in "${ALL_RUN_NAMES[@]}"; do
        DEST="runs/${RUN_NAME}/test_${TARGET_DATASET}.json"
        if [[ "$RERUN" != "1" && -f "$DEST" ]]; then
            echo "  [skip] test runs/${RUN_NAME} ($DEST already exists; RERUN=1 to force)"
            continue
        fi
        echo "========================================"
        echo "Test | runs/${RUN_NAME} -> eval on $TARGET_DATASET's reference held-out slice"
        echo "========================================"
        python detector.py --config "configs/$TARGET_DATASET/$MODEL.yaml" test \
            --checkpoint "runs/${RUN_NAME}/best.pt" --dataset "$TARGET_DATASET" \
            --eval-subset "$REFERENCE_SPLIT"
    done

    echo ""
    echo "========================================"
    echo "Summary (AUROC on $TARGET_DATASET's held-out reference slice)"
    echo "========================================"
    for RUN_NAME in "${ALL_RUN_NAMES[@]}"; do
        DEST="runs/${RUN_NAME}/test_${TARGET_DATASET}.json"
        if [[ -f "$DEST" ]]; then
            AUROC=$(python -c "import json; print(json.load(open('$DEST'))['metrics']['auroc'])")
            echo "  $RUN_NAME: AUROC=$AUROC"
        fi
    done
}

case "$PHASE" in
    extract) run_extract ;;
    label)   run_label ;;
    train)   run_train ;;
    test)    run_test ;;
    all)
        run_extract
        run_label
        run_train
        run_test
        ;;
esac
