#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stage=${1:-all}
case "$stage" in
    all|setup|data|train|smoke|eval|report) ;;
    *) echo "Usage: bash scripts/reproduce_libero.sh [all|setup|data|train|smoke|eval|report]" >&2; exit 2 ;;
esac
export BENCHMARK=libero MODE=cached NPROC_PER_NODE=8
export DATASET_DIR="${DATASET_DIR:-$PWD/data/libero}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
export HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
export UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/inductor" TRITON_CACHE_DIR="$PWD/.cache/triton"
unset VIRTUAL_ENV VJEPA2_HUB_DIR DATASET_REPOS SINGLE_SUITE TASK_RANGE_START TASK_RANGE_END
unset GRIPPER_TRANSFORM GRIPPER_THRESHOLD LANG_RANDOM_SUFFIX JOINT_FUTURE_DENOISING USE_PROPRIO ZERO_PROPRIO
unset DEVICE DTYPE VJEPA_MODEL HF_DATASETS_CACHE HF_HUB_CACHE TRANSFORMERS_CACHE
export MPLCONFIGDIR="$PWD/.cache/matplotlib" NUMBA_CACHE_DIR="$PWD/.cache/numba"
if [[ -d "$PWD/.runtime/magick/usr" ]]; then
    export MAGICK_HOME="$PWD/.runtime/magick/usr"
    export LD_LIBRARY_PATH="$MAGICK_HOME/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders"
fi
run=${RUN_NAME:-iclr_libero_base_$(date +%Y%m%d_%H%M%S)}
if [[ "$stage" =~ ^(smoke|eval|report)$ && -z "${RUN_NAME:-}" ]]; then
    echo "Set RUN_NAME to the existing training run for $stage" >&2
    exit 2
fi
echo "RUN_NAME=$run"
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ && "$DATASET_DIR" = /* ]] || exit 2
out="$PWD/outputs/$run"
train_dir="$PWD/train_out/$run"
plain="$PWD/third_party/LIBERO"
plus="$PWD/third_party/LIBERO-plus"
mkdir -p "$out" .runtime
exec 8>.runtime/reproduce.lock
flock -n 8 || { echo "A pipeline is active in $PWD"; exit 1; }
exec > >(tee -a "$out/pipeline.log") 2>&1
status() { printf '%s %s\n' "$(date -Is)" "$*" | tee "$out/status"; }
trap 'status "FAILED $stage line=$LINENO"' ERR
status "START $stage"
if [[ "$stage" =~ ^(all|data)$ && -n "${RAW_LIBERO:-}" ]]; then
    raw=$(realpath -m "$RAW_LIBERO")
    target=$(realpath -m "$DATASET_DIR")
    if [[ "$target/" == "$raw/"* || "$raw/" == "$target/"* ]]; then
        status "STOP unsafe dataset destination $target"; exit 1
    fi
fi
if [[ "$stage" == all && -e "$train_dir" ]]; then
    status "STOP existing run $train_dir"; exit 1
fi
if [[ "$stage" == report ]]; then
    python3 -m tools.libero_pipeline report "$out"
    status "COMPLETE report"
    exit 0
fi

if [[ "$stage" == setup || "$stage" == all ]]; then
    status SETUP
    bash scripts/setup.sh
fi
source scripts/runtime.sh
if [[ "$stage" == setup || "$stage" == all ]]; then
    "$PYTHON" -c 'from wand.image import Image; import mujoco, robosuite, bddl, wandb, imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'
    (export LIBERO_SOURCE="$plain"; source scripts/libero_sim.sh)
    [[ "$(git -C "$plain" rev-parse HEAD)" == 8f1084e3132a39270c3a13ebe37270a43ece2a01 ]]
    LIBERO_SOURCE="$plus" bash scripts/setup_libero_plus.sh
    for sim in "$plain" "$plus"; do
        (export LIBERO_SOURCE="$sim"; source scripts/libero_sim.sh
         "$PYTHON" -c 'from evaluation.libero_mot.eval_libero import benchmark; print(benchmark.__file__)')
    done
fi

if [[ "$stage" == all || "$stage" == data ]]; then
    status DATA
    mkdir -p "$DATASET_DIR"
    # Never preprocess in place on the source dataset.
    if [[ -n "${RAW_LIBERO:-}" ]]; then
        [[ -d "$RAW_LIBERO" && "$(realpath "$RAW_LIBERO")" != "$(realpath "$DATASET_DIR")" ]]
        for suite in libero_10 libero_goal libero_spatial libero_object; do
            name="${suite}_no_noops_lerobot"
            src="$RAW_LIBERO/$name"
            dst="$DATASET_DIR/$name"
            [[ ! -L "$dst" && -f "$src/meta/info.json" ]]
            mkdir -p "$dst"
            rsync -rtL "$src/meta" "$src/data" "$src/videos" "$dst/"
        done
    fi
    bash preprocess.sh
fi

if [[ "$stage" == all || "$stage" == train ]]; then
    status TRAIN
    if [[ -e "$train_dir" ]]; then
        status "STOP existing run $train_dir"; exit 1
    fi
    "$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 8, "Expected eight visible GPUs"'
    "$PYTHON" -m tools.validate_preprocess --dataset-dir "$DATASET_DIR"
    bash train.sh --run-name "$run" 2>&1 | tee "$out/train.log"
fi

if [[ "$stage" =~ ^(all|train|smoke|eval)$ ]]; then
    status CHECKPOINT
    CKPT=$("$PYTHON" -m tools.libero_pipeline checkpoint "$train_dir")
    export CKPT
    sha256sum "$CKPT" > "$out/checkpoint.current"
    if [[ -e "$out/checkpoint.sha256" ]]; then
        cmp "$out/checkpoint.current" "$out/checkpoint.sha256"
    else
        mv "$out/checkpoint.current" "$out/checkpoint.sha256"
    fi
fi

evaluate() (
    local name="$1" kind="$2"
    local flags=()
    export LIBERO_SOURCE="$plain" T5_DIR="pretrained_weights/WAN22" NUM_TRIALS=50
    export SUITES="libero_10 libero_goal libero_spatial libero_object"
    export SEED=7 NUM_INFERENCE_STEPS=10 REPLAN_STEPS=10 SAVE_VIDEO=1 RESUME=1
    export NUM_GPUS=8 MAX_TASKS_PER_GPU=2 DISPATCH_UNIT=persistent_worker ENV_CPU_THREADS=1
    export DESCRIPTION_SOURCE=mapping FAST_LIBERO_PLUS_NOISE=0
    export DINO_MODEL=pretrained_weights/dinov2-with-registers-large
    export OUT_DIR="$out/$name"
    if [[ "$name" == libero_plus ]]; then
        flags+=(--plus)
        export LIBERO_SOURCE="$plus" NUM_TRIALS=1 FAST_LIBERO_PLUS_NOISE=1
    fi
    [[ -d "$LIBERO_SOURCE/libero/libero/assets" ]]
    if [[ "$kind" == smoke ]]; then
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
        export NUM_GPUS=1 MAX_TASKS_PER_GPU=1 NUM_TRIALS=1 SUITES=libero_10
        export TASK_RANGE_START=0 TASK_RANGE_END=1 OUT_DIR="$out/smoke_$name"
    fi
    mkdir -p "$OUT_DIR"
    bash eval.sh "${flags[@]}" -- --compile-inference 2>&1 | tee -a "$OUT_DIR/launcher.log"
    if [[ "$kind" == smoke ]]; then
        "$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1]))["suite_stats"]["libero_10"]; assert s["tasks"]==s["trials"]==1' "$OUT_DIR/summary.json"
    fi
)

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
if [[ "$stage" == all || "$stage" == smoke || "$stage" == eval ]]; then
    for name in libero libero_plus; do
        status "SMOKE $name"
        evaluate "$name" smoke
    done
fi
if [[ "$stage" == all || "$stage" == eval ]]; then
    for name in libero libero_plus; do
        status "EVAL $name"
        evaluate "$name" full
    done
    "$PYTHON" -m tools.libero_pipeline report "$out"
    if [[ -f "$train_dir/swanlab.json" ]]; then
        CUDA_VISIBLE_DEVICES="" "${SWANLAB_PYTHON:-$PYTHON}" -m tools.swanlab_metrics \
            "$train_dir" --eval-report "$out/performance.json" || echo "SwanLab sync failed. See $out/performance.json" >&2
    fi
fi
status "COMPLETE $stage"
