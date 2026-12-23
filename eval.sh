#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK=libero

usage() {
    cat <<'EOF'
Usage:
  bash eval.sh [options] [-- extra eval_libero.py args]

Options:
  --suite NAME             LIBERO suite to run (default: libero_10)
  --suites "A B ..."       Space-separated suites to run
  --public                 Download and evaluate the official Copper-Policy weights
  --ckpt PATH              Evaluate a local checkpoint instead
  --plus                   Use LIBERO-Plus (one episode per task by default)
  --out-dir PATH           Override outputs/<benchmark>/<config>_YYYYMMDD_HHMMSS
  --num-gpus N             Use GPUs 0..N-1 when CUDA_VISIBLE_DEVICES is unset
  --max-tasks-per-gpu N    Concurrent tasks per GPU (default: 1)
  --dispatch-unit MODE     persistent_worker | task | task_chunk | episode
  --tasks-per-job N        Tasks per worker process when --dispatch-unit=task_chunk (default: 1)
  --episodes-per-job N     Episode chunk size when --dispatch-unit=episode (default: 1)
  --num-trials N           Episodes per task (LIBERO: 50, Plus: 1)
  --seed N                 Action-noise seed (default: 7)
  --num-inference-steps N  Denoising steps (default: 10)
  --replan-steps N         Executed actions per plan (default: 10)
  --t5-dir PATH            Directory with tokenizer/ and text_encoder/
  --dino-model NAME        DINO encoder
  --vjepa-model NAME       V-JEPA encoder
  --description-source SRC mapping (default), dataset, or benchmark
  --dataset-task-root PATH Root for dataset meta/tasks.jsonl
  --gripper-threshold X    Binary gripper open threshold (default: 0.5)
  --lang-random-suffix    Append a random semantic-neutral courtesy suffix to the instruction
  --lang-suffix-seed N    Optional base seed for choosing the courtesy suffix
  --use-proprio           Force-enable proprio token in eval
  --no-proprio            Force-disable proprio token in eval
  --zero-proprio          Keep proprio token but zero the normalized proprio vector
  --task-range START END   Run task ids in [START, END) for each suite
  --resume                 Continue a matching run with --out-dir
  --save-video / --no-save-video   Save rollout videos (default: on)
  -- --no-compile          Disable compiled inference
  -h, --help               Show this help

Common environment overrides:
  CKPT, OUT_DIR, SUITES, NUM_GPUS, MAX_TASKS_PER_GPU, DISPATCH_UNIT,
  TASKS_PER_JOB, EPISODES_PER_JOB, NUM_TRIALS,
  NUM_INFERENCE_STEPS, REPLAN_STEPS, SEED, T5_DIR, DINO_MODEL,
  DESCRIPTION_SOURCE, DATASET_TASK_ROOT, GRIPPER_THRESHOLD, SAVE_VIDEO,
  JOINT_FUTURE_DENOISING (default: 0), USE_PROPRIO, ZERO_PROPRIO,
  LANG_RANDOM_SUFFIX (default: 0), LANG_SUFFIX_SEED, RESUME,
  DATASET_REPOS, SINGLE_SUITE,
  MONITORING_INTERVAL
EOF
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
source "$ROOT_DIR/scripts/runtime.sh"

CKPT="${CKPT:-}"
OUT_DIR="${OUT_DIR:-}"
SUITES="${SUITES:-libero_10}"
NUM_GPUS="${NUM_GPUS:-8}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
DISPATCH_UNIT="${DISPATCH_UNIT:-persistent_worker}"
TASKS_PER_JOB="${TASKS_PER_JOB:-1}"
EPISODES_PER_JOB="${EPISODES_PER_JOB:-1}"
PLUS=0
NUM_TRIALS="${NUM_TRIALS:-}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
REPLAN_STEPS="${REPLAN_STEPS:-10}"
SEED="${SEED:-7}"
T5_DIR="${T5_DIR:-pretrained_weights/WAN22}"
DINO_MODEL="${DINO_MODEL:-pretrained_weights/dinov2-with-registers-large}"
VJEPA_MODEL="${VJEPA_MODEL:-vjepa2_1_vit_large_384}"
GRIPPER_TRANSFORM="${GRIPPER_TRANSFORM:-open_minus1_close1}"
DESCRIPTION_SOURCE="${DESCRIPTION_SOURCE:-mapping}"
DATASET_TASK_ROOT="${DATASET_TASK_ROOT:-$DATASET_DIR}"
GRIPPER_THRESHOLD="${GRIPPER_THRESHOLD:-0.5}"
LANG_RANDOM_SUFFIX="${LANG_RANDOM_SUFFIX:-0}"
LANG_SUFFIX_SEED="${LANG_SUFFIX_SEED:-}"
DTYPE="${DTYPE:-bf16}"
DEVICE="${DEVICE:-}"
SAVE_VIDEO="${SAVE_VIDEO:-1}"
JOINT_FUTURE_DENOISING="${JOINT_FUTURE_DENOISING:-0}"
USE_PROPRIO="${USE_PROPRIO:-}"
ZERO_PROPRIO="${ZERO_PROPRIO:-0}"
RESUME="${RESUME:-0}"
MONITORING_INTERVAL="${MONITORING_INTERVAL:-5}"
TASK_RANGE_START="${TASK_RANGE_START:-}"
TASK_RANGE_END="${TASK_RANGE_END:-}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_START_STR="$(date '+%F %T')"
RUN_START_EPOCH="$(date +%s)"

format_duration() {
    local total="$1"
    local h=$(( total / 3600 ))
    local m=$(( (total % 3600) / 60 ))
    local s=$(( total % 60 ))
    printf '%02dh%02dm%02ds' "$h" "$m" "$s"
}

normalize_dataset_repo_token() {
    local token="$1"
    token="${token##*/}"
    token="${token%/}"
    token="${token%_no_noops_lerobot}"
    printf '%s\n' "$token"
}

build_dataset_repo_suites() {
    local raw="$1"
    local -n out_suites_ref="$2"
    out_suites_ref=()
    [[ -n "$raw" ]] || return 0

    local normalized="${raw//,/ }"
    local token
    for token in $normalized; do
        [[ -n "$token" ]] || continue
        out_suites_ref+=("$(normalize_dataset_repo_token "$token")")
    done
}

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --plus) PLUS=1; shift ;;
        --suite)
            SUITES="$2"
            shift 2
            ;;
        --suites)
            SUITES="$2"
            shift 2
            ;;
        --public)
            select_checkpoint public
            shift
            ;;
        --ckpt)
            select_checkpoint "${2:-}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --max-tasks-per-gpu)
            MAX_TASKS_PER_GPU="$2"
            shift 2
            ;;
        --dispatch-unit)
            DISPATCH_UNIT="$2"
            shift 2
            ;;
        --episodes-per-job)
            EPISODES_PER_JOB="$2"
            shift 2
            ;;
        --tasks-per-job)
            TASKS_PER_JOB="$2"
            shift 2
            ;;
        --num-trials)
            NUM_TRIALS="$2"
            shift 2
            ;;
        --description-source)
            DESCRIPTION_SOURCE="$2"
            shift 2
            ;;
        --dataset-task-root)
            DATASET_TASK_ROOT="$2"
            shift 2
            ;;
        --gripper-threshold)
            GRIPPER_THRESHOLD="$2"
            shift 2
            ;;
        --lang-random-suffix)
            LANG_RANDOM_SUFFIX=1
            shift
            ;;
        --lang-suffix-seed)
            LANG_SUFFIX_SEED="$2"
            shift 2
            ;;
        --num-inference-steps)
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --replan-steps)
            REPLAN_STEPS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --t5-dir)
            T5_DIR="$2"
            shift 2
            ;;
        --dino-model)
            DINO_MODEL="$2"
            shift 2
            ;;
        --vjepa-model)
            VJEPA_MODEL="$2"
            shift 2
            ;;
        --task-range)
            TASK_RANGE_START="$2"
            TASK_RANGE_END="$3"
            shift 3
            ;;
        --save-video)
            SAVE_VIDEO=1
            shift
            ;;
        --no-save-video)
            SAVE_VIDEO=0
            shift
            ;;
        --use-proprio)
            USE_PROPRIO=1
            shift
            ;;
        --no-proprio)
            USE_PROPRIO=0
            shift
            ;;
        --zero-proprio)
            ZERO_PROPRIO=1
            shift
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            for arg in "$@"; do
                case "$arg" in
                    --public|--ckpt|--ckpt=*|--out-dir|--out-dir=*|--config-name|--config-name=*|--resume)
                        echo "Run identity options cannot be overridden after -- ($arg)" >&2
                        exit 2 ;;
                esac
            done
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$PLUS" == 1 ]]; then
    export COPPER_LIBERO_BACKEND=libero-plus
    export LIBERO_CONFIG_PATH="$ROOT_DIR/.runtime/libero-plus"
    NUM_TRIALS="${NUM_TRIALS:-1}"
    export LIBERO_SOURCE="${LIBERO_SOURCE:-$ROOT_DIR/third_party/LIBERO-plus}"
    export FAST_LIBERO_PLUS_NOISE="${FAST_LIBERO_PLUS_NOISE:-1}"
else
    export COPPER_LIBERO_BACKEND=libero
    NUM_TRIALS="${NUM_TRIALS:-50}"
fi
REQUESTED_DATASETS=""
if [[ -n "${SINGLE_SUITE:-}" ]]; then
    REQUESTED_DATASETS="$SINGLE_SUITE"
elif [[ -n "${DATASET_REPOS:-}" ]]; then
    REQUESTED_DATASETS="$DATASET_REPOS"
fi
if [[ -n "$REQUESTED_DATASETS" ]]; then
    DATASET_SUITE_ARRAY=()
    build_dataset_repo_suites "$REQUESTED_DATASETS" DATASET_SUITE_ARRAY
    if (( ${#DATASET_SUITE_ARRAY[@]} > 0 )); then
        SUITES="${DATASET_SUITE_ARRAY[*]}"
    fi
fi

resolve_public_policy
if [[ ! -f "$CKPT" ]]; then
    echo "Checkpoint not found: $CKPT" >&2
    exit 1
fi

if [[ -n "$TASK_RANGE_START" && -z "$TASK_RANGE_END" ]]; then
    echo "--task-range requires START and END" >&2
    exit 2
fi

if (( NUM_GPUS <= 0 )); then
    echo "NUM_GPUS must be > 0" >&2
    exit 2
fi
if (( MAX_TASKS_PER_GPU <= 0 )); then
    echo "MAX_TASKS_PER_GPU must be > 0" >&2
    exit 2
fi
if [[ "$DISPATCH_UNIT" != "task" && "$DISPATCH_UNIT" != "task_chunk" && "$DISPATCH_UNIT" != "episode" && "$DISPATCH_UNIT" != "persistent_worker" ]]; then
    echo "DISPATCH_UNIT must be task, task_chunk, episode, or persistent_worker" >&2
    exit 2
fi
if ! [[ "$TASKS_PER_JOB" =~ ^[0-9]+$ ]] || (( TASKS_PER_JOB <= 0 )); then
    echo "TASKS_PER_JOB must be a positive integer" >&2
    exit 2
fi
if (( EPISODES_PER_JOB <= 0 )); then
    echo "EPISODES_PER_JOB must be > 0" >&2
    exit 2
fi
if (( NUM_TRIALS <= 0 )); then
    echo "NUM_TRIALS must be > 0" >&2
    exit 2
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
    NUM_GPUS="${#GPU_ARRAY[@]}"
else
    GPU_ARRAY=()
    for ((gpu = 0; gpu < NUM_GPUS; gpu++)); do
        GPU_ARRAY+=("$gpu")
    done
fi

read -r -a SUITE_ARRAY <<< "$SUITES"
if (( ${#SUITE_ARRAY[@]} == 0 )); then
    echo "No suites specified" >&2
    exit 2
fi

"$PYTHON" -m tools.check_runtime
if [[ "$PLUS" == 1 ]]; then
    bash "$ROOT_DIR/scripts/setup_libero_plus.sh"
fi
source "$ROOT_DIR/scripts/libero_sim.sh"
mkdir -p pretrained_weights
components=(dino vjepa)
if [[ "$T5_DIR" == pretrained_weights/WAN22 ]]; then components+=(text); fi
flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights "${components[@]}"

prepare_eval_output "$COPPER_LIBERO_BACKEND" "$RESUME" \
    "suites=${SUITE_ARRAY[*]}" "tasks=$TASK_RANGE_START:$TASK_RANGE_END" \
    "trials=$NUM_TRIALS" "dtype=$DTYPE" "text=$DESCRIPTION_SOURCE" \
    "gripper=$GRIPPER_TRANSFORM:$GRIPPER_THRESHOLD" "zero_proprio=$ZERO_PROPRIO" \
    "suffix=$LANG_RANDOM_SUFFIX:$LANG_SUFFIX_SEED" "source=$LIBERO_SOURCE" \
    "noise=${FAST_LIBERO_PLUS_NOISE:-0}" "${EXTRA_ARGS[@]}"
TASK_FILE="$OUT_DIR/tasks_${RUN_ID}.txt"
LOG_DIR="$OUT_DIR/logs_${RUN_ID}"
STATUS_DIR="$OUT_DIR/status_${RUN_ID}"
PID_FILE="$OUT_DIR/pids_${RUN_ID}.txt"
FAILED_FILE="$OUT_DIR/failed_tasks_${RUN_ID}.txt"
mkdir -p "$LOG_DIR" "$STATUS_DIR"
: > "$PID_FILE"
: > "$FAILED_FILE"

python - "$TASK_FILE" "$TASK_RANGE_START" "$TASK_RANGE_END" "$DISPATCH_UNIT" "$NUM_TRIALS" "$EPISODES_PER_JOB" "$TASKS_PER_JOB" "${SUITE_ARRAY[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path
from libero.libero import benchmark
from evaluation.libero_mot.summarize import read_classification

task_file = sys.argv[1]
task_start = None if sys.argv[2] == "" else int(sys.argv[2])
task_end = None if sys.argv[3] == "" else int(sys.argv[3])
dispatch_unit = sys.argv[4]
num_trials = int(sys.argv[5])
episodes_per_job = int(sys.argv[6])
tasks_per_job = int(sys.argv[7])
suites = sys.argv[8:]
benchmark_dict = benchmark.get_benchmark_dict()
categories = {}
classification = None
if os.environ["COPPER_LIBERO_BACKEND"] == "libero-plus":
    classification = read_classification(Path(benchmark.__file__).with_name("task_classification.json"))

with open(task_file, "w", encoding="utf-8") as f:
    for suite in suites:
        if suite not in benchmark_dict:
            choices = ", ".join(sorted(benchmark_dict))
            raise SystemExit(f"Unknown LIBERO suite: {suite}. Choices: {choices}")
        task_suite = benchmark_dict[suite]()
        if classification is not None:
            entries = classification[suite]
            if (len(entries) != task_suite.n_tasks or
                    any(task_suite.get_task(i).name != item["name"] for i, item in enumerate(entries))):
                raise ValueError(f"Plus classification and task order differ for {suite}")
            categories[suite] = [item["category"] for item in entries]
        start = 0 if task_start is None else max(0, task_start)
        end = int(task_suite.n_tasks) if task_end is None else min(int(task_suite.n_tasks), task_end)
        if start >= end:
            raise SystemExit(f"Empty task range for {suite}: [{start}, {end})")
        if dispatch_unit == "task_chunk":
            for chunk_start in range(start, end, tasks_per_job):
                chunk_end = min(end, chunk_start + tasks_per_job)
                f.write(f"{suite},{chunk_start},{chunk_end}\n")
        else:
            for task_id in range(start, end):
                if dispatch_unit == "episode":
                    for episode_start in range(0, num_trials, episodes_per_job):
                        episode_end = min(num_trials, episode_start + episodes_per_job)
                        f.write(f"{suite},{task_id},{episode_start},{episode_end}\n")
                else:
                    f.write(f"{suite},{task_id}\n")
if categories:
    path = Path(task_file).parent / "plus_categories.json"
    if path.exists() and json.loads(path.read_text()) != categories:
        raise ValueError("Plus classification changed. Use a new output directory.")
    path.write_text(json.dumps(categories, ensure_ascii=False))
PY

GENERATED_TOTAL_JOBS="$(wc -l < "$TASK_FILE")"
if (( GENERATED_TOTAL_JOBS == 0 )); then
    echo "No jobs generated." >&2
    exit 2
fi

if [[ "$RESUME" == "1" || "$RESUME" == "true" || "$RESUME" == "True" ]]; then
python - "$TASK_FILE" "$OUT_DIR" "$DISPATCH_UNIT" "$NUM_TRIALS" <<'PY'
import json
import re
import sys
from pathlib import Path

task_file = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
dispatch_unit = sys.argv[3]
num_trials = int(sys.argv[4])


def suite_result_files(suite_dir: Path):
    parts_dir = suite_dir / "_parts"
    if parts_dir.exists():
        paths = parts_dir.glob("*_results.json")
    else:
        paths = suite_dir.glob("*_results.json")
    return sorted(paths, key=lambda path: (path.stat().st_mtime, path.name))


def result_episode_outcomes(payload: dict) -> dict[int, bool]:
    outcomes: dict[int, bool] = {}
    for episode_idx in payload.get("failure_episodes", []):
        outcomes[int(episode_idx)] = False
    for episode_idx in payload.get("success_episodes", []):
        outcomes[int(episode_idx)] = True
    if outcomes:
        return outcomes

    episode_indices = payload.get("episode_indices")
    if isinstance(episode_indices, list) and len(episode_indices) == 1:
        total_episodes = int(payload.get("total_episodes", 0) or 0)
        successes = int(payload.get("successes", 0) or 0)
        if total_episodes == 1:
            outcomes[int(episode_indices[0])] = successes > 0
    return outcomes


suite_cache: dict[str, dict[int, dict[int, bool]]] = {}


def load_suite_outcomes(suite: str) -> dict[int, dict[int, bool]]:
    if suite in suite_cache:
        return suite_cache[suite]

    suite_dir = out_dir / suite
    suite_outcomes: dict[int, dict[int, bool]] = {}
    if suite_dir.exists():
        for result_file in suite_result_files(suite_dir):
            try:
                payload = json.loads(result_file.read_text())
            except Exception as exc:
                print(f"[resume-filter] warning: failed to read {result_file}: {exc}", file=sys.stderr)
                continue
            payload_task_id = payload.get("task_id")
            if payload_task_id is None:
                match = re.search(r"_task(\d+)", result_file.stem)
                if match is None:
                    continue
                payload_task_id = int(match.group(1))
            payload_task_id = int(payload_task_id)
            task_outcomes = suite_outcomes.setdefault(payload_task_id, {})
            for episode_idx, success in result_episode_outcomes(payload).items():
                task_outcomes[int(episode_idx)] = bool(success)

    suite_cache[suite] = suite_outcomes
    return suite_outcomes


pending = []
skipped = 0
for raw_line in task_file.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line:
        continue
    parts = line.split(",")
    suite = parts[0]
    task_id = int(parts[1])
    outcomes = load_suite_outcomes(suite).get(task_id, {})
    if dispatch_unit == "episode":
        episode_start = int(parts[2])
        episode_end = int(parts[3])
        requested = range(episode_start, episode_end)
        if all(episode_idx in outcomes for episode_idx in requested):
            skipped += 1
            continue
    elif dispatch_unit == "task_chunk":
        task_start = int(parts[1])
        task_end = int(parts[2])
        if all(
            all(episode_idx in load_suite_outcomes(suite).get(task_id, {}) for episode_idx in range(num_trials))
            for task_id in range(task_start, task_end)
        ):
            skipped += 1
            continue
    else:
        if all(episode_idx in outcomes for episode_idx in range(num_trials)):
            skipped += 1
            continue
    pending.append(line)

task_file.write_text("".join(f"{line}\n" for line in pending), encoding="utf-8")
print(f"[resume-filter] skipped={skipped} pending={len(pending)} from {task_file}")
PY
fi

if [[ -n "${EVAL_TASK_MANIFEST:-}" ]]; then
    python - "$TASK_FILE" "$EVAL_TASK_MANIFEST" <<'PY'
import sys
from pathlib import Path
path, manifest = map(Path, sys.argv[1:])
allowed = set(manifest.read_text().splitlines())
lines = [line for line in path.read_text().splitlines() if line in allowed]
path.write_text(''.join(line + '\n' for line in lines))
print(f'[node-shard] assigned pending tasks: {len(lines)}')
PY
fi
TOTAL_JOBS="$(wc -l < "$TASK_FILE")"
SKIPPED_JOBS=0
if [[ "$RESUME" == "1" || "$RESUME" == "true" || "$RESUME" == "True" ]]; then
    TOTAL_JOBS="$(wc -l < "$TASK_FILE")"
    SKIPPED_JOBS=$(( GENERATED_TOTAL_JOBS - TOTAL_JOBS ))
fi

if (( TOTAL_JOBS == 0 )); then
    echo "No pending jobs after resume filtering."
    if [[ -d "$OUT_DIR" ]]; then
        python evaluation/libero_mot/summarize.py --out-dir "$OUT_DIR" --suite "${SUITE_ARRAY[@]}"
    fi
    exit 0
fi

BASE_ARGS=(
    --ckpt "$CKPT"
    --config-name "$CONFIG_NAME"
    --num-trials "$NUM_TRIALS"
    --num-inference-steps "$NUM_INFERENCE_STEPS"
    --replan-steps "$REPLAN_STEPS"
    --gripper-transform "$GRIPPER_TRANSFORM"
    --gripper-threshold "$GRIPPER_THRESHOLD"
    --description-source "$DESCRIPTION_SOURCE"
    --dataset-task-root "$DATASET_TASK_ROOT"
    --out-dir "$OUT_DIR"
    --dtype "$DTYPE"
    --t5-dir "$T5_DIR"
    --dino-model "$DINO_MODEL"
    --vjepa-model "$VJEPA_MODEL"
)

if [[ -n "$DEVICE" ]]; then
    BASE_ARGS+=(--device "$DEVICE")
fi
if [[ -n "$SEED" && "$SEED" != "none" && "$SEED" != "None" ]]; then
    BASE_ARGS+=(--seed "$SEED")
fi
if [[ "$LANG_RANDOM_SUFFIX" == "1" || "$LANG_RANDOM_SUFFIX" == "true" || "$LANG_RANDOM_SUFFIX" == "True" ]]; then
    BASE_ARGS+=(--lang-random-suffix)
fi
if [[ -n "$LANG_SUFFIX_SEED" && "$LANG_SUFFIX_SEED" != "none" && "$LANG_SUFFIX_SEED" != "None" ]]; then
    BASE_ARGS+=(--lang-suffix-seed "$LANG_SUFFIX_SEED")
fi
if [[ "$SAVE_VIDEO" == "1" || "$SAVE_VIDEO" == "true" || "$SAVE_VIDEO" == "True" ]]; then
    BASE_ARGS+=(--save-video)
fi
if [[ "$JOINT_FUTURE_DENOISING" == "1" || "$JOINT_FUTURE_DENOISING" == "true" || "$JOINT_FUTURE_DENOISING" == "True" ]]; then
    BASE_ARGS+=(--joint-future-denoising)
fi
if [[ "$USE_PROPRIO" == "1" || "$USE_PROPRIO" == "true" || "$USE_PROPRIO" == "True" ]]; then
    BASE_ARGS+=(--use-proprio)
elif [[ "$USE_PROPRIO" == "0" || "$USE_PROPRIO" == "false" || "$USE_PROPRIO" == "False" ]]; then
    BASE_ARGS+=(--no-proprio)
fi
if [[ "$ZERO_PROPRIO" == "1" || "$ZERO_PROPRIO" == "true" || "$ZERO_PROPRIO" == "True" ]]; then
    BASE_ARGS+=(--zero-proprio)
fi
if [[ "$RESUME" == "1" || "$RESUME" == "true" || "$RESUME" == "True" ]]; then
    BASE_ARGS+=(--resume)
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
    BASE_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "$DISPATCH_UNIT" == "persistent_worker" ]]; then
    GPU_IDS="$(IFS=,; echo "${GPU_ARRAY[*]}")"
    RPC_RETRY_INTERVAL="${RPC_RETRY_INTERVAL:-20}"
    echo "=== Persistent LIBERO evaluation ==="
    echo "suites              : ${SUITE_ARRAY[*]}"
    echo "jobs pending        : $TOTAL_JOBS"
    echo "dispatch granularity: 1 task (TASKS_PER_JOB is ignored)"
    echo "gpus                : ${GPU_ARRAY[*]}"
    echo "env clients / gpu   : $MAX_TASKS_PER_GPU (model inference stays batch=1)"
    echo "policy RPC retry    : ${RPC_RETRY_INTERVAL}s"
    echo "trials / task       : $NUM_TRIALS"
    echo "inference denoise k : $NUM_INFERENCE_STEPS"
    echo "checkpoint          : $CKPT"
    echo "output dir          : $OUT_DIR"
    echo "logs                : $LOG_DIR"
    PERSISTENT_EXTRA_ARGS=()
    if [[ "${FAST_LIBERO_PLUS_NOISE:-0}" == "1" ]]; then
        PERSISTENT_EXTRA_ARGS+=(--fast-libero-plus-noise)
    fi
    python evaluation/libero_mot/eval_libero_persistent.py \
        --task-file "$TASK_FILE" \
        --gpu-ids "$GPU_IDS" \
        --log-dir "$LOG_DIR" \
        --max-tasks-per-gpu "$MAX_TASKS_PER_GPU" \
        --rpc-retry-interval "$RPC_RETRY_INTERVAL" \
        --env-cpu-threads "${ENV_CPU_THREADS:-1}" \
        "${PERSISTENT_EXTRA_ARGS[@]}" \
        "${BASE_ARGS[@]}"
    python evaluation/libero_mot/summarize.py --out-dir "$OUT_DIR" --suite "${SUITE_ARRAY[@]}"
    exit 0
fi

declare -A GPU_LOAD=()
declare -A PID_GPU=()
declare -A PID_TASK=()
declare -A PID_TASK_KEY=()
declare -A PID_STATUS=()
declare -A TASK_EXPECTED_JOBS=()
declare -A TASK_COMPLETED_JOBS=()
RUNNING_PIDS=()
PENDING_INDEX=0
COMPLETED_JOBS=0

for gpu in "${GPU_ARRAY[@]}"; do
    GPU_LOAD["$gpu"]=0
done

terminate_running() {
    for pid in "${RUNNING_PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap 'echo "Interrupted, terminating running eval tasks..." >&2; terminate_running; exit 130' INT TERM

pick_gpu() {
    local best_gpu=""
    local best_load=999999
    local gpu load
    for gpu in "${GPU_ARRAY[@]}"; do
        load="${GPU_LOAD[$gpu]}"
        if (( load < MAX_TASKS_PER_GPU && load < best_load )); then
            best_load="$load"
            best_gpu="$gpu"
        fi
    done
    echo "$best_gpu"
}

write_task_aggregate() {
    local suite="$1"
    local task_id="$2"
    python evaluation/libero_mot/summarize.py \
        --out-dir "$OUT_DIR" \
        --suite "$suite" \
        --task-id "$task_id"
}

launch_task() {
    local suite="$1"
    local task_id="$2"
    local gpu="$3"
    local episode_start="${4:-}"
    local episode_end="${5:-}"
    local task_end="${6:-}"
    local job_suffix="task${task_id}"
    local result_tag="gpu0_task${task_id}"
    if [[ -n "$task_end" ]]; then
        job_suffix="tasks$(printf '%03d_%03d' "$task_id" "$task_end")"
        result_tag=""
    fi
    if [[ -n "$episode_start" && -n "$episode_end" ]]; then
        job_suffix="${job_suffix}_ep$(printf '%04d_%04d' "$episode_start" "$episode_end")"
        result_tag="${result_tag}_ep$(printf '%04d_%04d' "$episode_start" "$episode_end")"
    fi
    local status_file="$STATUS_DIR/${suite}_${job_suffix}.status"
    local log_file="$LOG_DIR/${suite}_${job_suffix}_gpu${gpu}.log"
    local result_file="$OUT_DIR/$suite/_parts/${result_tag}_results.json"

    echo "[$(date '+%F %T')] launch suite=$suite task=$task_id episode_range=${episode_start:-all}:${episode_end:-all} gpu=$gpu log=$log_file"

    (
        set +e
        cmd=(
            python evaluation/libero_mot/eval_libero.py
            "${BASE_ARGS[@]}"
            --suite "$suite"
        )
        if [[ -n "$task_end" ]]; then
            cmd+=(--task-range "$task_id" "$task_end")
        else
            cmd+=(--task-range "$task_id" "$((task_id + 1))")
            cmd+=(--result-tag "$result_tag")
        fi
        if [[ -n "$episode_start" && -n "$episode_end" ]]; then
            cmd+=(--episode-range "$episode_start" "$episode_end")
        fi
        CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "${cmd[@]}" > "$log_file" 2>&1 &
        child_pid=$!
        trap 'kill "$child_pid" 2>/dev/null; wait "$child_pid" 2>/dev/null; exit 143' INT TERM
        wait "$child_pid"
        rc=$?
        if [[ $rc -eq 0 ]]; then
            echo "SUCCESS|$gpu|$rc|$log_file" > "$status_file"
        else
            echo "FAILED|$gpu|$rc|$log_file" > "$status_file"
        fi
        exit 0
    ) &

    local pid=$!
    RUNNING_PIDS+=("$pid")
    PID_GPU["$pid"]="$gpu"
    PID_TASK["$pid"]="$suite,$job_suffix"
    if [[ -n "$task_end" ]]; then
        PID_TASK_KEY["$pid"]="$suite,$task_id,$task_end"
    else
        PID_TASK_KEY["$pid"]="$suite,$task_id"
    fi
    PID_STATUS["$pid"]="$status_file"
    GPU_LOAD["$gpu"]=$(( GPU_LOAD["$gpu"] + 1 ))
    echo "$pid $suite $job_suffix $gpu $log_file" >> "$PID_FILE"
}

cleanup_completed() {
    local still_running=()
    local pid status_file status gpu rc log_file task task_key task_suite task_id

    for pid in "${RUNNING_PIDS[@]}"; do
        status_file="${PID_STATUS[$pid]}"
        if [[ ! -f "$status_file" ]]; then
            still_running+=("$pid")
            continue
        fi

        wait "$pid" 2>/dev/null || true
        IFS='|' read -r status gpu rc log_file < "$status_file"
        task="${PID_TASK[$pid]}"
        task_key="${PID_TASK_KEY[$pid]}"
        GPU_LOAD["${PID_GPU[$pid]}"]=$(( GPU_LOAD["${PID_GPU[$pid]}"] - 1 ))

        if [[ "$status" == "SUCCESS" ]]; then
            COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
        local overall_completed=$(( SKIPPED_JOBS + COMPLETED_JOBS ))
        echo "[$(date '+%F %T')] done $task gpu=${PID_GPU[$pid]} ($overall_completed/$GENERATED_TOTAL_JOBS, run=$COMPLETED_JOBS/$TOTAL_JOBS)"
        if [[ "$DISPATCH_UNIT" == "task_chunk" ]]; then
            local chunk_suite chunk_start chunk_end
            IFS=',' read -r chunk_suite chunk_start chunk_end <<< "$task_key"
            for ((task_id = chunk_start; task_id < chunk_end; task_id++)); do
                if ! write_task_aggregate "$chunk_suite" "$task_id"; then
                    echo "[$(date '+%F %T')] failed to aggregate ${chunk_suite},${task_id} after chunk completion" | tee -a "$FAILED_FILE" >&2
                    still_running=()
                    local other_pid
                    for other_pid in "${RUNNING_PIDS[@]}"; do
                        if [[ "$other_pid" != "$pid" ]]; then
                            still_running+=("$other_pid")
                        fi
                    done
                    RUNNING_PIDS=("${still_running[@]}")
                    terminate_running
                    return 1
                fi
            done
        else
            TASK_COMPLETED_JOBS["$task_key"]=$(( ${TASK_COMPLETED_JOBS["$task_key"]:-0} + 1 ))
            if (( TASK_COMPLETED_JOBS["$task_key"] == TASK_EXPECTED_JOBS["$task_key"] )); then
                IFS=',' read -r task_suite task_id <<< "$task_key"
                if ! write_task_aggregate "$task_suite" "$task_id"; then
                    echo "[$(date '+%F %T')] failed to aggregate $task_key after final episode completed" | tee -a "$FAILED_FILE" >&2
                    still_running=()
                    local other_pid
                    for other_pid in "${RUNNING_PIDS[@]}"; do
                        if [[ "$other_pid" != "$pid" ]]; then
                            still_running+=("$other_pid")
                        fi
                    done
                    RUNNING_PIDS=("${still_running[@]}")
                    terminate_running
                    return 1
                fi
            fi
        fi
        else
            echo "[$(date '+%F %T')] failed $task gpu=${PID_GPU[$pid]} rc=$rc log=$log_file" | tee -a "$FAILED_FILE" >&2
            still_running=()
            local other_pid
            for other_pid in "${RUNNING_PIDS[@]}"; do
                if [[ "$other_pid" != "$pid" ]]; then
                    still_running+=("$other_pid")
                fi
            done
            RUNNING_PIDS=("${still_running[@]}")
            terminate_running
            return 1
        fi

        unset "PID_GPU[$pid]" "PID_TASK[$pid]" "PID_TASK_KEY[$pid]" "PID_STATUS[$pid]"
    done

    RUNNING_PIDS=("${still_running[@]}")
    return 0
}

print_status() {
    local pending=$(( TOTAL_JOBS - PENDING_INDEX ))
    local running="${#RUNNING_PIDS[@]}"
    local overall_completed=$(( SKIPPED_JOBS + COMPLETED_JOBS ))
    local overall_pending=$(( GENERATED_TOTAL_JOBS - overall_completed - running ))
    echo "[$(date '+%F %T')] status completed=$overall_completed/$GENERATED_TOTAL_JOBS running=$running pending=$overall_pending"
    if (( SKIPPED_JOBS > 0 )); then
        echo "  resumed progress  : skipped=$SKIPPED_JOBS, finished_this_run=$COMPLETED_JOBS/$TOTAL_JOBS"
    fi
    local gpu
    for gpu in "${GPU_ARRAY[@]}"; do
        echo "  gpu $gpu: ${GPU_LOAD[$gpu]}/$MAX_TASKS_PER_GPU"
    done
}

echo "=== Parallel LIBERO evaluation ==="
echo "suites              : ${SUITE_ARRAY[*]}"
echo "dispatch unit       : $DISPATCH_UNIT"
echo "tasks / job         : $TASKS_PER_JOB"
echo "episodes / job      : $EPISODES_PER_JOB"
echo "jobs total          : $GENERATED_TOTAL_JOBS ($TASK_FILE)"
echo "jobs skipped        : $SKIPPED_JOBS"
echo "jobs pending        : $TOTAL_JOBS"
echo "gpus                : ${GPU_ARRAY[*]}"
echo "max tasks / gpu     : $MAX_TASKS_PER_GPU"
echo "trials / task       : $NUM_TRIALS"
echo "description source  : $DESCRIPTION_SOURCE"
echo "dataset task root   : $DATASET_TASK_ROOT"
echo "gripper threshold   : $GRIPPER_THRESHOLD"
echo "lang rnd suffix     : $LANG_RANDOM_SUFFIX"
echo "lang suffix seed    : ${LANG_SUFFIX_SEED:-<none>}"
echo "zero proprio        : $ZERO_PROPRIO"
echo "resume              : $RESUME"
echo "checkpoint          : $CKPT"
echo "output dir          : $OUT_DIR"
echo "logs                : $LOG_DIR"
echo "start time          : $RUN_START_STR"

mapfile -t TASKS < "$TASK_FILE"
for task_spec in "${TASKS[@]}"; do
    if [[ "$DISPATCH_UNIT" == "episode" ]]; then
        if [[ ! "$task_spec" =~ ^libero_[a-z0-9_]+,[0-9]+,[0-9]+,[0-9]+$ ]]; then
            echo "Invalid task entry in $TASK_FILE: $task_spec" >&2
            exit 2
        fi
        IFS=',' read -r suite task_id episode_start episode_end <<< "$task_spec"
    elif [[ "$DISPATCH_UNIT" == "task_chunk" ]]; then
        if [[ ! "$task_spec" =~ ^libero_[a-z0-9_]+,[0-9]+,[0-9]+$ ]]; then
            echo "Invalid task chunk entry in $TASK_FILE: $task_spec" >&2
            exit 2
        fi
        IFS=',' read -r suite task_start task_end <<< "$task_spec"
        for ((task_id = task_start; task_id < task_end; task_id++)); do
            task_key="${suite},${task_id}"
            TASK_EXPECTED_JOBS["$task_key"]=$(( ${TASK_EXPECTED_JOBS["$task_key"]:-0} + 1 ))
            : "${TASK_COMPLETED_JOBS["$task_key"]:=0}"
        done
    elif [[ ! "$task_spec" =~ ^libero_[a-z0-9_]+,[0-9]+$ ]]; then
        echo "Invalid task entry in $TASK_FILE: $task_spec" >&2
        exit 2
    else
        IFS=',' read -r suite task_id <<< "$task_spec"
        task_key="${suite},${task_id}"
        TASK_EXPECTED_JOBS["$task_key"]=$(( ${TASK_EXPECTED_JOBS["$task_key"]:-0} + 1 ))
        : "${TASK_COMPLETED_JOBS["$task_key"]:=0}"
    fi
done
LAST_STATUS_AT=0

while (( COMPLETED_JOBS < TOTAL_JOBS )); do
    cleanup_completed || {
        echo "Evaluation stopped because at least one task failed. See $FAILED_FILE" >&2
        exit 1
    }

    while (( PENDING_INDEX < TOTAL_JOBS )); do
        gpu="$(pick_gpu)"
        if [[ -z "$gpu" ]]; then
            break
        fi
        IFS=',' read -r suite task_id episode_start episode_end <<< "${TASKS[$PENDING_INDEX]}"
        PENDING_INDEX=$((PENDING_INDEX + 1))
        if [[ "$DISPATCH_UNIT" == "episode" ]]; then
            launch_task "$suite" "$task_id" "$gpu" "$episode_start" "$episode_end"
        elif [[ "$DISPATCH_UNIT" == "task_chunk" ]]; then
            launch_task "$suite" "$task_id" "$gpu" "" "" "$episode_start"
        else
            launch_task "$suite" "$task_id" "$gpu"
        fi
        sleep 0.2
    done

    now="$(date +%s)"
    if (( now - LAST_STATUS_AT >= 30 )); then
        print_status
        LAST_STATUS_AT="$now"
    fi

    if (( COMPLETED_JOBS < TOTAL_JOBS )); then
        sleep "$MONITORING_INTERVAL"
    fi
done

echo "All tasks completed successfully. Generating summary..."
python evaluation/libero_mot/summarize.py --out-dir "$OUT_DIR" --suite "${SUITE_ARRAY[@]}"
RUN_END_STR="$(date '+%F %T')"
RUN_END_EPOCH="$(date +%s)"
RUN_ELAPSED="$(( RUN_END_EPOCH - RUN_START_EPOCH ))"
echo "=== Evaluation timing ==="
echo "start time          : $RUN_START_STR"
echo "end time            : $RUN_END_STR"
echo "total wall time     : $(format_duration "$RUN_ELAPSED")"
