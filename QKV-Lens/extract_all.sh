#!/bin/bash
# Extract + label the QKV-Lens Q-only field for Qwen2.5-7B-Instruct across
# every dataset that has a configs/<dataset>/qwen2.5_7b_instruct.yaml.
#
#   bash extract_all.sh                           # extract + label, all datasets
#   bash extract_all.sh extract                   # phase 1 only (GPU)
#   bash extract_all.sh label                     # phase 2 only (judge API, no GPU)
#   LABEL_MODE=ollama bash extract_all.sh label    # local Ollama judge instead of the API
set -euo pipefail

PHASE=${1:-all}
case "$PHASE" in
    extract|label|all) ;;
    *) echo "usage: $0 [extract|label|all]"; exit 1 ;;
esac

MODEL=qwen2.5_7b_instruct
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

run_extract() {
    for DATASET in "${DATASETS[@]}"; do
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
    for DATASET in "${DATASETS[@]}"; do
        echo "========================================"
        echo "Label | Dataset: $DATASET | Model: $MODEL"
        echo "========================================"
        python detector.py --config "configs/$DATASET/$MODEL.yaml" label --mode "${LABEL_MODE:-api}"
    done
    if [[ "${LABEL_MODE:-api}" == "ollama" ]]; then
        bash scripts/ollama.sh stop
    fi
}

case "$PHASE" in
    extract) run_extract ;;
    label)   run_label ;;
    all)
        run_extract
        run_label
        ;;
esac
