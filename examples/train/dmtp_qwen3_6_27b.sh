#!/usr/bin/env bash
# Original 27B recipe. Other native-MTP targets can use dmtp_residual.sh directly.
set -euo pipefail
export MODEL=${MODEL:-Qwen/Qwen3.6-27B}
export REFERENCE=${REFERENCE:-../DMTP/Qwen3.6-27B-DMTP}
if [[ -z ${DATASET:-} ]]; then
    dataset=hf:Huang2020/qwen3.6-27B-reasoning-regen
    export DATASET="$dataset:sharegpt_exploded:train"
    export EXTRA_DATASET="$dataset:perfectblend_exploded:train"
fi
exec bash "$(dirname "$0")/dmtp_residual.sh" "$@"
