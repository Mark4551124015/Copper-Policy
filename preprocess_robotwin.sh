#!/usr/bin/env bash
set -Eeuo pipefail
BENCHMARK=robotwin
source "$(dirname "${BASH_SOURCE[0]}")/scripts/runtime.sh"
if [[ "$MODE" == cached || -n "${ROBOTWIN_V30_ROOT:-}" ]]; then
    command -v ffmpeg >/dev/null || { echo "RoboTwin preprocessing requires ffmpeg on PATH" >&2; exit 1; }
fi
"$PYTHON" -m tools.check_runtime
mkdir -p "$DATASET_DIR" pretrained_weights
exec 9>"$DATASET_DIR/.copper-preprocess.lock"
flock 9

if [[ -n "${ROBOTWIN_V30_ROOT:-}" ]]; then
    "$PYTHON" -m tools.convert_robotwin_v3_to_v21 --source-root "$ROBOTWIN_V30_ROOT" \
        --dest-root "$DATASET_DIR" --dataset-variant clean
fi
"$PYTHON" -m tools.validate_robotwin --dataset-root "$DATASET_DIR" --raw
"$PYTHON" -m tools.compute_libero_global_stats --dataset-root "$DATASET_DIR"
bash scripts/prepare_text.sh

if [[ "$MODE" == cached ]]; then
    flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights vjepa
    workers="${NUM_WORKERS:-8}"
    devices="${VJEPA_DEVICES:-$("$PYTHON" -c 'import torch; print(",".join(f"cuda:{i}" for i in range(torch.cuda.device_count())))')}"
    "$PYTHON" -m tools.preprocess_lmdb --dataset_dir "$DATASET_DIR" --dataset_variant clean \
        --view_preset robotwin --num_workers "$workers" --frame_jpeg_quality 95 \
        --frame_jpeg_subsampling 0 --video_backend ffmpeg
    "$PYTHON" -m tools.preprocess_vjepa --dataset_dir "$DATASET_DIR" --dataset_variant clean \
        --view_preset robotwin --frame_source lmdb --encode_mode single_frame \
        --model_name vjepa2_1_vit_large_384 --device "$devices" --dtype bfloat16 \
        --num_workers "$workers" --prefetch_factor 2 --max_encode_frames 256 --overwrite
    "$PYTHON" -m tools.compute_vjepa_spatial_norm --vjepa-root "$DATASET_DIR" \
        --teacher-dim 1024 --num-workers "$workers"
    "$PYTHON" -m tools.validate_robotwin --dataset-root "$DATASET_DIR"
fi
