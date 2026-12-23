#!/usr/bin/env bash
# Source from a release launcher to select the same interpreter in all workers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${BENCHMARK:-}" && "${CONFIG_NAME:-}" == iclr_robotwin_base ]]; then
    BENCHMARK=robotwin
fi
export BENCHMARK="${BENCHMARK:-libero}"
case "$BENCHMARK" in
    libero)
        export UV_PROJECT_ENVIRONMENT="$ROOT/.venv291"
        export DATASET_DIR="${DATASET_DIR:-$ROOT/data/libero}"
        export CONFIG_NAME=iclr_libero_base
        ;;
    robotwin)
        export UV_PROJECT_ENVIRONMENT="$ROOT/.venv291-robotwin"
        export ROBOTWIN_DATASET_DIR="${ROBOTWIN_DATASET_DIR:-${DATASET_DIR:-$ROOT/data/robotwin}}"
        export ROBOTWIN_DATASET_DIR="$(realpath -m "$ROBOTWIN_DATASET_DIR")"
        export DATASET_DIR="$ROBOTWIN_DATASET_DIR"
        export CONFIG_NAME=iclr_robotwin_base
        ;;
    *) echo "BENCHMARK must be libero or robotwin" >&2; exit 2 ;;
esac
export TORCH_HOME="${TORCH_HOME:-$ROOT/.cache/torch}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ROOT/.cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/.cache/triton}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$ROOT/.cache/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PYTHONPATH="$ROOT"
export LIBERO_CONFIG_PATH="$ROOT/.runtime/libero"
PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
export ENABLE_SWANLAB="${ENABLE_SWANLAB:-1}"
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-copper_opensource}"
if [[ -z "${SWANLAB_PYTHON:-}" && -x "$ROOT/.venv-swanlab/bin/python" ]]; then
    export SWANLAB_PYTHON="$ROOT/.venv-swanlab/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "Create the release environment with bash scripts/setup.sh" >&2
    exit 1
fi

export MODE="${MODE:-cached}"
if [[ "$MODE" != cached && "$MODE" != online ]]; then
    echo "MODE must be cached or online" >&2
    exit 2
fi

checkpoint_selected=0
select_checkpoint() {
    if (( checkpoint_selected )) || [[ -z "$1" || "$1" == --* ]]; then
        echo "Choose either --public or --ckpt PATH." >&2
        exit 2
    fi
    CKPT="$1"
    checkpoint_selected=1
}

resolve_public_policy() {
    if [[ -z "$CKPT" ]]; then
        echo "Choose --public or provide a checkpoint with --ckpt PATH or CKPT." >&2
        exit 2
    fi
    if [[ "$CKPT" == public ]]; then
        mkdir -p pretrained_weights
        flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights "$BENCHMARK-policy"
        CKPT="$ROOT/pretrained_weights/copper_policy/$BENCHMARK/policy.pt"
    fi
}

# Explicit output paths support resuming. A new run always gets its own directory.
prepare_eval_output() {
    local backend="$1" resume="$2"
    shift 2
    if [[ -z "$OUT_DIR" ]]; then
        local base="outputs/$backend/${CONFIG_NAME}_$(date +%Y%m%d_%H%M%S)" suffix=0
        mkdir -p "outputs/$backend"
        OUT_DIR="$base"
        while ! mkdir "$OUT_DIR" 2>/dev/null; do
            [[ -d "$OUT_DIR" ]] || { echo "Cannot create $OUT_DIR" >&2; return 1; }
            suffix=$((suffix + 1))
            OUT_DIR="${base}_${suffix}"
        done
    else
        mkdir -p "$OUT_DIR"
    fi
    exec {eval_lock_fd}<"$OUT_DIR"
    flock -n "$eval_lock_fd" || { echo "Evaluation active in $OUT_DIR" >&2; return 1; }
    "$PYTHON" -m tools.eval_output "$OUT_DIR" "$CKPT" "$resume" \
        "backend=$backend" "config=$CONFIG_NAME" "seed=$SEED" \
        "denoise=$NUM_INFERENCE_STEPS" "replan=$REPLAN_STEPS" \
        "t5=$T5_DIR" "dino=$DINO_MODEL" "vjepa=$VJEPA_MODEL" \
        "proprio=$USE_PROPRIO" "joint_future=$JOINT_FUTURE_DENOISING" "$@"
}
