#!/usr/bin/env bash
# Run from the repository root in the speculators Linux training environment.
set -euo pipefail

model=${MODEL:?Set MODEL to the target checkpoint with native MTP weights}
data_args=(--data "${DATASET:?Set DATASET to your training data}")
if [[ -n ${EXTRA_DATASET:-} ]]; then data_args+=(--data "$EXTRA_DATASET"); fi
if [[ -n ${REFERENCE:-} && -n ${TEMPLATE:-} || -z ${REFERENCE:-}${TEMPLATE:-} ]]; then
    echo "Set REFERENCE to a matching draft config, or TEMPLATE to adapt a config to MODEL." >&2
    exit 2
fi
run=${RUN_DIR:?Set RUN_DIR to a new run directory}
vllm_gpus=${VLLM_GPUS:-0,1,2,3}
train_gpus=${TRAIN_GPUS:-4,5,6,7}
port=${VLLM_PORT:-8000}
epochs=${EPOCHS:-3}
endpoint="http://127.0.0.1:$port"
IFS=, read -ra verifier_devices <<< "$vllm_gpus"
IFS=, read -ra training_devices <<< "$train_gpus"
init_args=()
case "${1:-}" in
    scratch) [[ $# == 1 ]] || exit 2 ;;
    warmstart)
        [[ $# == 2 || ( $# == 3 && $3 == --allow-partial ) ]] || exit 2
        init_args=(--source "$2" "${@:3}")
        ;;
    *) echo "Usage: $0 scratch | warmstart SOURCE [--allow-partial]" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$run")"
mkdir "$run"
run=$(cd "$run" && pwd)
mkdir -p "$run/checkpoints" "$run/hidden_states"
converter=speculators.convert.dmtp.reference
reference=${REFERENCE:-}
if [[ -n ${TEMPLATE:-} ]]; then
    reference="$run/recipe"
    adapt_cmd=(python -m "$converter" adapt --reference "$TEMPLATE" --verifier "$model" --output "$reference")
    if [[ -n ${MASK_TOKEN_ID:-} ]]; then adapt_cmd+=(--mask-token-id "$MASK_TOKEN_ID"); fi
    if [[ -n ${TARGET_LAYER_IDS:-} ]]; then
        read -ra ids <<< "$TARGET_LAYER_IDS"
        adapt_cmd+=(--target-layer-ids "${ids[@]}")
    fi
    printf '%q ' "${adapt_cmd[@]}" > "$run/checkpoints/adapt_command.txt"
    printf '\n' >> "$run/checkpoints/adapt_command.txt"
    "${adapt_cmd[@]}"
fi
settings=$(python -c 'import json, sys
from pathlib import Path
c = json.loads((Path(sys.argv[1]) / "config.json").read_text())
print(c["max_position_embeddings"], c.get("num_anchors", 512), *[i + 1 for i in c["dflash_config"]["target_layer_ids"]])' "$reference")
read -ra values <<< "$settings"
seq_length=${SEQ_LENGTH:-${values[0]}}
anchors=${MAX_ANCHORS:-${values[1]}}
layers=("${values[@]:2}")
if (( seq_length <= 0 || seq_length > values[0] )); then
    echo "SEQ_LENGTH must be within the draft context length ${values[0]}." >&2
    exit 2
fi
init_cmd=(python -m "$converter" init --reference "$reference" --verifier "$model"
          --output "$run/init" "${init_args[@]}")
printf '%q ' "${init_cmd[@]}" > "$run/checkpoints/init_command.txt"
printf '\n' >> "$run/checkpoints/init_command.txt"
"${init_cmd[@]}" 2>&1 | tee "$run/init.log"

if curl -fsS --max-time 2 "$endpoint/health" >/dev/null 2>&1; then
    echo "Port $port already has a healthy server. Set VLLM_PORT to a free port." >&2
    exit 1
fi
CUDA_VISIBLE_DEVICES="$vllm_gpus" python scripts/launch_vllm.py train "$model" \
    --provenance-dir "$run/checkpoints" --hidden-states-path "$run/hidden_states" \
    --target-layer-ids "${layers[@]}" --include-last-layer -- \
    --port "$port" --tensor-parallel-size "${#verifier_devices[@]}" >"$run/vllm.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
until curl -fsS --max-time 5 "$endpoint/health" >/dev/null 2>&1; do
    kill -0 "$server_pid" 2>/dev/null || { tail -n 40 "$run/vllm.log" >&2; exit 1; }
    sleep 2
done

if [[ -n ${MAX_SAMPLES:-} ]]; then data_args+=(--max-samples "$MAX_SAMPLES"); fi
speculators prepare-data --model "$model" "${data_args[@]}" --seq-length "$seq_length" \
    --render-endpoint "$endpoint" --output "$run/data"
sharding=()
if (( ${#training_devices[@]} > 1 )); then sharding=(--fsdp-shard); fi
CUDA_VISIBLE_DEVICES="$train_gpus" torchrun --standalone --nproc-per-node "${#training_devices[@]}" \
    -m speculators.train --speculator-type dmtp2 --from-pretrained "$run/init" \
    --verifier-name-or-path "$model" --target-layer-ids "${layers[@]}" \
    --data-path "$run/data" --hidden-states-path "$run/hidden_states" \
    --vllm-endpoint "$endpoint/v1" --on-missing generate "${sharding[@]}" \
    --total-seq-len "$seq_length" --max-anchors "$anchors" --epochs "$epochs" \
    --optimizer adamw --lr "${LR:-3e-4}" --loss-fn ce --save-path "$run/checkpoints"
python -m "$converter" export --reference "$reference" \
    --checkpoint "$run/checkpoints/$((epochs - 1))" --output "$run/draft"
