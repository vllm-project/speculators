#!/bin/bash
# Online D-MTP v1.5 Joint Training -- Qwen3.6-35B-A3B, continued from the
# open-source DFlash2 checkpoint (the blog's "From ckpt" + "Joint Training"
# recipe, https://sylvan820.github.io/D-MTP/v1.5.html).
#
# Pipeline (4 steps):
#   0. Warm-start: convert the DFlash2 draft into a D-MTP2 checkpoint with
#      --train-mtp (python -m speculators.convert.dmtp.warmstart). External
#      z-lab-style DFlash2 checkpoints are auto-converted first. The dual
#      anchors come from the [A, T1, MASK x (B-2)] block layout and the T1
#      residual starts zero-initialized, so step 0 reproduces the source
#      DFlash2 behavior exactly.
#   1. prepare-data: tokenize the dataset.
#   2. launch vLLM: serves the verifier and streams aux hidden states.
#   3. train: finetune from the warm-started checkpoint via --from-pretrained.
#      With train_mtp baked into the config, the MTP block trains jointly:
#      T1 is matched to the frozen verifier distribution with LogTV
#      (--loss-fn nla is the same -log sum min(p,q) objective, applied to the
#      continuation slots too, per the v1.5 joint loss), while the detached
#      fusion branch keeps tail gradients out of the MTP.
#
# Frozen-MTP variant (v1 "From ckpt" route): drop --train-mtp in step 0 or
# pass --no-dmtp-train-mtp in step 3; T1 then stays governed by the frozen
# native MTP and only the draft/selector/fusion update.
#
# Hard requirements (same as the frozen-MTP warm-start script):
#   1. The verifier must ship native mtp.* weights (Qwen3.6-35B-A3B does).
#   2. TARGET_LAYER_IDS must equal the aux layer ids baked into the DFlash2
#      checkpoint, in speculators convention (z-lab target_layer_ids + 1).
#   3. DFlash2/D-MTP2 needs the FULL verifier vocabulary.
#
# Usage: copy, adjust the configuration block, then:
#   bash examples/train/dmtp2_qwen3_6_35b_a3b_warmstart_v15_joint_online.sh

set -euo pipefail

# ============ Configuration ============
MODEL="/data/nfs/model/Qwen3.6-35B-A3B"            # verifier (native MTP)
DFLASH2_CKPT="/data/nfs/model/Qwen3.6-35B-A3B-DFlash2"  # open-source DFlash2 draft
RUN_DIR="/efs/c00958241/train/dmtp/qwen3.6-35b-a3b-v15"
WARMSTART_CKPT="$RUN_DIR/dmtp2_v15_warmstart"
OUTPUT_DIR="$RUN_DIR/dmtp2_v15_joint_online"

DATASET="hf:inference-optimization/speculators-ci-datasets:tutorial_regen"
VLLM_PORT=8000
MAX_SAMPLES=5000
SEQ_LENGTH=8192
EPOCHS=3
LR=3e-4
T1_LOSS_ALPHA=1.0   # weight of the T1 LogTV term (v1.5 joint loss)

# Must match the DFlash2 checkpoint (see header).
TARGET_LAYER_IDS="2 7 12 17 23 28 33 38"
DRAFT_VOCAB_SIZE=248320
MAX_ANCHORS=3072

# GPU assignments (online training needs separate GPUs for vLLM and training)
VLLM_GPUS="0,1,2,3"
VLLM_DP_SIZE=1
VLLM_TP_SIZE=4
TRAIN_GPUS="4,5,6,7"
NUM_TRAIN_GPUS=4
# =======================================

echo "=== Step 0: Warm-starting D-MTP2 v1.5 (joint) from DFlash2 ==="
if [[ -f "$WARMSTART_CKPT/config.json" ]]; then
    echo "Warm-start checkpoint already exists at $WARMSTART_CKPT -- skipping."
else
    python -m speculators.convert.dmtp.warmstart "$DFLASH2_CKPT" \
        --verifier "$MODEL" \
        --output "$WARMSTART_CKPT" \
        --train-mtp
fi

echo "=== Step 1: Preparing data ==="
speculators prepare-data \
    --model "$MODEL" \
    --data "$DATASET" \
    --output "$OUTPUT_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --seq-length "$SEQ_LENGTH"

echo "=== Step 2: Launching vLLM server ==="
CUDA_VISIBLE_DEVICES="$VLLM_GPUS" python scripts/launch_vllm.py "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    -- --data-parallel-size "$VLLM_DP_SIZE" \
    --tensor-parallel-size "$VLLM_TP_SIZE" \
    --port "$VLLM_PORT" &
VLLM_PID=$!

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

echo "=== Step 3: Joint training (MTP T1 LogTV + DFlash2 continuation) ==="
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun \
    --standalone --nproc_per_node "$NUM_TRAIN_GPUS" \
    -m speculators.train \
    --verifier-name-or-path "$MODEL" \
    --data-path "$OUTPUT_DIR" \
    --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --speculator-type dmtp2 \
    --from-pretrained "$WARMSTART_CKPT" \
    --draft-vocab-size "$DRAFT_VOCAB_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --total-seq-len "$SEQ_LENGTH" \
    --max-anchors "$MAX_ANCHORS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --loss-fn nla \
    --t1-loss-alpha "$T1_LOSS_ALPHA" \
    --on-missing generate

echo "Done. Checkpoints saved to $OUTPUT_DIR/checkpoints/"
