#!/bin/bash
# QKV-Lens with LoFiT on Llama-2-7B-Chat, for an interactive GPU allocation:
#
#   salloc --gpus-per-node=l40s:1 --cpus-per-task=24 --mem=32G --time=12:00:00 --account=aip-lsigal
#   bash scripts/qkv_lens.sh             # everything below, in order
#   bash scripts/qkv_lens.sh qv_tqa      # only the runs whose name contains this
#
# Finished runs are skipped and every step before the final evaluation is cached, so running it again continues where it stopped.
# Safe next to another steer job: it writes to its own cache (cache/qkv) and starts its own judge server.

set -uo pipefail
cd "$(dirname "$0")/.."
: "${SLURM_JOB_ID:?run this inside an allocation, see the salloc line at the top}"
ONLY=${1:-}

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.12
[[ -d $SLURM_TMPDIR/env ]] || virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"

# HF_TOKEN must already be set in your environment -- never hardcode a token here.
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export HF_HOME=/home/ahmedubc/scratch/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The shared Ollama binary and models, but this job's own port, log and pid file: two jobs on one node would otherwise share one server.
SHARED_OLLAMA=$HOME/scratch/ollama
export OLLAMA_DIR=$SLURM_TMPDIR/ollama
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 10000))
export OLLAMA_NOPRUNE=1
mkdir -p "$OLLAMA_DIR"
for part in bin lib models; do ln -sfn "$SHARED_OLLAMA/$part" "$OLLAMA_DIR/$part"; done
[[ -x $OLLAMA_DIR/bin/ollama ]] || { echo "no Ollama in $SHARED_OLLAMA; run: bash scripts/ollama.sh install" >&2; exit 1; }
trap 'bash scripts/ollama.sh stop' EXIT

bash scripts/install.sh || exit 1
python -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name() if ok else ''); sys.exit(not ok)" \
  || { echo "no usable GPU on $(hostname)" >&2; exit 1; }

# Starts from a copy of the shared cache's baselines and verdicts. Appending to one file from two nodes can corrupt it.
CACHE=cache/qkv
mkdir -p "$CACHE"
for part in baselines judge; do [[ -d $CACHE/$part ]] || { cp -r "cache/$part" "$CACHE/.$part.tmp" && mv "$CACHE/.$part.tmp" "$CACHE/$part"; }; done

MODEL=llama2_7b_chat
# REAL's released heads, the ones real_lofit steers.
RELEASED=(--set qkv_lens.head_sorted_dir=src/real_common/released_head_sorted --set qkv_lens.ranking_model_name=llama2-chat-7B)

lofit() {
  local name=$1; shift
  [[ $name == *"$ONLY"* ]] || return 0
  bash scripts/run.sh $MODEL qkv_lens "${name}_$MODEL" --set cache_root=$CACHE "${RELEASED[@]}" "$@" || echo "[qkv_lens.sh] $name FAILED" >&2
}

# The method on Q+V, and on V alone, where it differs from real_lofit only in the token weights.
lofit qkv_lofit_qv_tqa --set qkv_lens.site=qv
lofit qkv_lofit_v_tqa  --set qkv_lens.site=v
