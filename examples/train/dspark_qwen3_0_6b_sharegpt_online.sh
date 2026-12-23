#!/bin/bash
# Online DSpark Training Script
#
# Runs the full online DSpark training pipeline using the unified `speculators`
# CLI end-to-end: response regeneration, data preparation, and training (with
# hidden states generated on-the-fly from a live vLLM server). DSpark extends
# DFlash with a Markov head (intra-block token dependency) and a confidence
# head (per-position acceptance prediction); the pipeline is the DFlash one
# plus a few DSpark-specific flags.
#
# Usage: Copy this script, modify the configuration variables below, then run:
#   bash examples/train/dspark_qwen3_0_6b_sharegpt_online.sh
#
# For a detailed walkthrough, see
# https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/train/

### Example E2E run for DSpark Qwen3-0.6B on 5k samples from ShareGPT ###

# Note: With just 5k samples, performance will be low, but it is enough to verify
# the pipeline works and DSpark is learning (the Markov head should lift
# later-position accuracy over plain DFlash).

set -euo pipefail

# ============ Configuration ============
MODEL="Qwen/Qwen3-0.6B"
# Output JSONL from response regeneration (Step 0).
DATASET="./sharegpt_Qwen3-0.6B.jsonl"
OUTPUT_DIR="./output/dspark_qwen3_0_6b_sharegpt"
VLLM_PORT=8000
MAX_SAMPLES=5000
SEQ_LENGTH=4096
EPOCHS=5
LR=3e-4
# Packed token slots per optimizer update = SEQ_LENGTH x NUM_TRAIN_GPUS x GRAD_ACCUM.
# Before changing it, see docs/user_guide/hyperparameter_selection/learning_rate_and_batch_size.md
# Note: this script sets only --lr, so Muon uses the same value; the guide's recipe sets --lr and --muon-lr separately.
GRAD_ACCUM=1

# DSpark-specific parameters
SPECULATOR_TYPE="dspark"
BLOCK_SIZE=8
MAX_ANCHORS=3072
NUM_LAYERS=3
DRAFT_VOCAB_SIZE=32000
TARGET_LAYER_IDS="2 14 25"  # Must match vLLM's eagle_aux_hidden_state_layer_ids

# Markov + confidence head settings
MARKOV_RANK=256
MARKOV_HEAD_TYPE="vanilla"   # vanilla | gated | rnn
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
CONFIDENCE_HEAD_ALPHA=1.0

# GPU assignments (online training needs separate GPUs for vLLM and training)
VLLM_GPUS="0"
TRAIN_GPUS="1"
NUM_TRAIN_GPUS=1
# =======================================

# Step 0: Regenerate target responses; the helper starts and stops its server
bash scripts/response_regeneration/run_all.sh \
    --model "$MODEL" --dataset sharegpt \
    --gpus "$VLLM_GPUS" --port "$VLLM_PORT" \
    --limit "$MAX_SAMPLES" --max-tokens "$SEQ_LENGTH" \
    --outfile "$DATASET" --resume

# Step 1: Launch vLLM server in the background
# The same server serves both prepare-data's render endpoint (Step 2) and the
# hidden-state stream during training (Step 3), so it must expose the target
# layers via --target-layer-ids.
echo "=== Step 1: Launching vLLM server ==="
CUDA_VISIBLE_DEVICES="$VLLM_GPUS" python scripts/launch_vllm.py "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    -- --port "$VLLM_PORT" &
VLLM_PID=$!

# Ensure vLLM is cleaned up on exit
cleanup() {
    echo "Stopping vLLM server..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for vLLM server to be ready..."
until curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; do
    sleep 2
done
echo "vLLM server ready."

# Step 2: Prepare data
# Pretokenized JSONL skips rendering; conversation-only JSONL uses the live server.
echo "=== Step 2: Preparing data ==="
speculators prepare-data \
    --model "$MODEL" \
    --data "$DATASET" \
    --output "$OUTPUT_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --seq-length "$SEQ_LENGTH" \
    --no-skip-token-freq \
    --render-endpoint "http://localhost:${VLLM_PORT}"

# Step 3: Train DSpark against the live vLLM server
echo "=== Step 3: Training ==="
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun \
    --standalone --nproc_per_node "$NUM_TRAIN_GPUS" \
    -m speculators.train \
    --verifier-name-or-path "$MODEL" \
    --data-path "$OUTPUT_DIR" \
    --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --draft-vocab-size "$DRAFT_VOCAB_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --total-seq-len "$SEQ_LENGTH" \
    --gradient-accumulation-steps "$GRAD_ACCUM" \
    --speculator-type "$SPECULATOR_TYPE" \
    --block-size "$BLOCK_SIZE" \
    --max-anchors "$MAX_ANCHORS" \
    --num-layers "$NUM_LAYERS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --markov-rank "$MARKOV_RANK" \
    --markov-head-type "$MARKOV_HEAD_TYPE" \
    --enable-confidence-head \
    --confidence-head-with-markov \
    --loss-fn "$LOSS_FN" \
    --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
    --on-missing generate

echo "Done. Checkpoints saved to $OUTPUT_DIR/checkpoints/"
