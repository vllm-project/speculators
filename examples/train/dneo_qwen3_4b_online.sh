#!/bin/bash
# Online DNeo Training Script
#
# Trains a DNeo drafter for Qwen3-4B with hidden states generated on the fly by
# a live vLLM server, optionally with rejection memory (the next block attends
# to the target's features at the previous block's rejected drafts).
#
#   REJECTION_MEMORY=off         plain DNeo
#   REJECTION_MEMORY=per-branch  memory, one extraction request per branch (any target)
#   REJECTION_MEMORY=masked      memory, one masked request per document (Qwen3)
#
# Needs hs_connectors installed in vLLM's environment (memory modes).
#
# Usage: Copy this script, modify the configuration variables below, then run:
#   REJECTION_MEMORY=masked bash examples/train/dneo_qwen3_4b_online.sh
#
# For a detailed walkthrough, see
# https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dneo/

set -euo pipefail

# ============ Configuration ============
MODEL="Qwen/Qwen3-4B"
# Prepared data (speculators prepare-data output) of target responses.
DATA_PATH="./output/qwen3_4b_prepared"
OUTPUT_DIR="./output/dneo_qwen3_4b"
VLLM_PORT=8000
SEQ_LENGTH=2048
EPOCHS=1
LR=3e-4

SPECULATOR_TYPE="dneo"
BLOCK_SIZE=16
MAX_ANCHORS=512
# DNeo's default protocol taps these layers of Qwen3-4B; the server also
# captures the final hidden state (--include-last-layer).
TARGET_LAYER_IDS="0 17 21 24 28 31 35"

REJECTION_MEMORY="${REJECTION_MEMORY:-off}"   # off | per-branch | masked

# GPU assignments (online training needs separate GPUs for vLLM and training)
VLLM_GPUS="0"
TRAIN_GPUS="1"
# =======================================

VLLM_ARGS=(--port "$VLLM_PORT" --block-size 16)
TRAIN_ARGS=()
case "$REJECTION_MEMORY" in
    off) ;;
    per-branch) TRAIN_ARGS=(--simulated-memory --memory-lookahead) ;;
    masked)
        # opt in to hs_connectors' branch prefill model (off for any other server)
        export HS_CONNECTORS_BRANCH_PREFILL=1
        VLLM_ARGS+=(--hf-overrides '{"architectures": ["Qwen3ForBranchPrefill"]}'
                    --attention-backend FLEX_ATTENTION)
        TRAIN_ARGS=(--simulated-memory --memory-masked --memory-lookahead) ;;
    *) echo "REJECTION_MEMORY must be off, per-branch or masked" >&2; exit 1 ;;
esac

# Step 1: Launch the hidden-states server in the background
echo "=== Step 1: Launching vLLM server ==="
CUDA_VISIBLE_DEVICES="$VLLM_GPUS" python scripts/launch_vllm.py "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS --include-last-layer \
    --provenance-dir "$OUTPUT_DIR" \
    -- "${VLLM_ARGS[@]}" &
VLLM_PID=$!

cleanup() {
    echo "Stopping vLLM server..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for vLLM server to be ready..."
for _ in $(seq 900); do  # up to 30 minutes
    curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1 && break
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM server exited" >&2; exit 1; }
    sleep 2
done
curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1 \
    || { echo "vLLM server not ready after 30 minutes" >&2; exit 1; }
echo "vLLM server ready."

# Step 2: Train DNeo against the live vLLM server
echo "=== Step 2: Training (rejection memory: $REJECTION_MEMORY) ==="
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" python -m speculators train \
    --speculator-type "$SPECULATOR_TYPE" \
    --verifier-name-or-path "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --data-path "$DATA_PATH" \
    --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
    --on-missing generate \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --total-seq-len "$SEQ_LENGTH" \
    --block-size "$BLOCK_SIZE" \
    --max-anchors "$MAX_ANCHORS" \
    --loss-fn ce \
    --per-position-loss-weight dpace \
    "${TRAIN_ARGS[@]}"

echo "Done. Checkpoints saved to $OUTPUT_DIR/checkpoints/"
