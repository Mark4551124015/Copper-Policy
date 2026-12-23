#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/runtime.sh"
"$PYTHON" -m tools.check_runtime
if [[ "$BENCHMARK" == robotwin ]]; then
    "$PYTHON" -m tools.validate_robotwin --dataset-root "$DATASET_DIR" --raw
else
    "$PYTHON" -m tools.prepare_data --check-only
fi
test -f "$DATASET_DIR/empty_emb.pt" || { echo "Run preprocess.sh first" >&2; exit 1; }
components=(wan dino)
if [[ "$MODE" == online ]]; then
    components+=(vjepa)
elif [[ ! -f "$DATASET_DIR/vjepa_spatial_norm.json" ]]; then
    echo "Run cached preprocess.sh first" >&2
    exit 1
fi
mkdir -p pretrained_weights
flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights "${components[@]}"
exec "$PYTHON" -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" \
    -m wan_va.train_semantic_mot --config-name "$CONFIG_NAME" "$@"
