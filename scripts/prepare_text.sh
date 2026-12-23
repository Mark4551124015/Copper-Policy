#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"

if [[ "$BENCHMARK" == robotwin ]]; then
    args=(--dataset_variant clean --max_length 128)
else
    args=(--max_length 64 --empty-length 512)
fi
mkdir -p pretrained_weights
flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights text
exec "$PYTHON" -m tools.preprocess_text_emb --dataset_dir "$DATASET_DIR" \
    --model_id pretrained_weights/WAN22 --device cuda:0 --dtype bfloat16 "${args[@]}"
