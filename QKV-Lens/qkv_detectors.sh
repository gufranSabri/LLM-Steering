#!/bin/bash
# Extract, label, train, and test the QKV hallucination detector for the four
# target models on TruthfulQA: Llama-2-7b, Llama-3.1-8B-Instruct, Qwen2.5-7B,
# Qwen2.5-7B-Instruct (configs/truthfulqa/*.yaml). Full QKV field (not Q+K --
# the paper's own best-performing combo, see docs/paper_narrative/narrative.md
# representation-ablation table -- this run deliberately keeps V too) at
# n_segments = num_heads (num_kv_heads for Qwen's GQA; see src/config.py's
# CANONICAL_N_SEGMENTS and each config's own comment).
#
# Trains TWO detectors per model (fold0, fold1) on the SAME 2-fold question
# partition src/qkv_lens/run.py (the main repo, one level up) steers with --
# fold0's detector trains only on fold 0's questions and is used to steer
# fold 1, fold1's detector trains only on fold 1's questions and is used to
# steer fold 0. This guarantees a detector never sees the questions it's
# later used to steer; see ../src/qkv_lens/fold_splits.py and
# ../docs/qkv_lens_for_locate.md for why a single, mostly-trained-on
# detector would leak test-set information into qkv_lens's STEER/eval.
#
#   bash qkv_detectors.sh                  # extract + label + train + test, all 4 models, both folds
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
N_QUESTIONS=817
NUM_FOLD=2
MODELS=(
    llama2_7b
    llama3.1_8b_instruct
    qwen2.5_7b
    qwen2.5_7b_instruct
)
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
    ensure_fold_split
    for MODEL in "${MODELS[@]}"; do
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
    done
}

run_test() {
    ensure_fold_split
    for MODEL in "${MODELS[@]}"; do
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
