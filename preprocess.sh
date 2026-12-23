#!/usr/bin/env bash
set -Eeuo pipefail
if [[ "${BENCHMARK:-}" == robotwin || ( -z "${BENCHMARK:-}" && "${CONFIG_NAME:-}" == iclr_robotwin_base ) ]]; then
    exec bash "$(dirname "${BASH_SOURCE[0]}")/preprocess_robotwin.sh" "$@"
fi
source "$(dirname "${BASH_SOURCE[0]}")/scripts/runtime.sh"
"$PYTHON" -m tools.check_runtime
mkdir -p "$DATASET_DIR"
exec 9>"$DATASET_DIR/.copper-preprocess.lock"
flock 9
"$PYTHON" -m tools.prepare_data
"$PYTHON" -m tools.compute_libero_global_stats --dataset-root "$DATASET_DIR"
bash scripts/prepare_text.sh

if [[ "${MODE:-cached}" == cached ]]; then
    flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights vjepa
    workers="${NUM_WORKERS:-8}"
    vjepa_devices="${VJEPA_DEVICES:-$("$PYTHON" -c 'import torch; print(",".join(f"cuda:{i}" for i in range(torch.cuda.device_count())))')}"
    "$PYTHON" -m tools.preprocess_lmdb \
        --dataset_dir "$DATASET_DIR" --view_preset libero --num_workers "$workers" \
        --frame_jpeg_quality 95 --frame_jpeg_subsampling 0 --video_backend ffmpeg
    "$PYTHON" -m tools.preprocess_vjepa \
        --dataset_dir "$DATASET_DIR" --frame_source video --view_preset libero \
        --model_name vjepa2_1_vit_large_384 --encode_mode selfpair \
        --device "$vjepa_devices" --dtype bfloat16 --num_workers "$workers" \
        --prefetch_factor 2 --video_backend ffmpeg --max_encode_frames 64 --overwrite
    "$PYTHON" -m tools.compute_vjepa_spatial_norm \
        --vjepa-root "$DATASET_DIR" --teacher-dim 1024 --num-workers "$workers"
    "$PYTHON" -m tools.validate_preprocess --dataset-dir "$DATASET_DIR"
fi
