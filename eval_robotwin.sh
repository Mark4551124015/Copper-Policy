#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash "$0" "$@"
fi

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK=robotwin

export EVAL_SUMMARY_START_TS="${EVAL_SUMMARY_START_TS:-$(date +%s)}"
export EVAL_SUMMARY_START_ISO="${EVAL_SUMMARY_START_ISO:-$(date '+%Y-%m-%d %H:%M:%S %z')}"

resolve_robotwin_tasks() {
    local robotwin_root="$1"
    python - "$robotwin_root" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]).expanduser().resolve()
env_tasks = {p.stem for p in (root / "envs").glob("*.py") if not p.stem.startswith("_")}
inst_tasks = {p.stem for p in (root / "description" / "task_instruction").glob("*.json")}
tasks = sorted(env_tasks & inst_tasks)
for task in tasks:
    print(task)
PY
}

usage() {
    cat <<'EOF'
Usage:
  bash eval_robotwin.sh [options]

Options:
  --task NAME              RobotWin task name; repeatable
  --tasks "A B ..."        Space- or comma-separated task names
  --public                 Download and evaluate the official Copper-Policy weights
  --ckpt PATH              Evaluate a local checkpoint instead
  --out-dir PATH           Override outputs/robotwin/<config>_YYYYMMDD_HHMMSS
  --config-name NAME       wan_va config key (default: iclr_robotwin_base)
  --task-config NAME       RoboTwin task config yaml basename (default: demo_clean)
  --instruction-type NAME  RoboTwin instruction split (default: seen)
  --num-episodes N         Evaluation episodes per task (default: 50)
  --robotwin-root PATH     RoboTwin repository root
  --gpu-id N               GPU id forwarded to RoboTwin (default: 0)
  --gpu-ids "0,1,2,3"      Comma- or space-separated GPU ids
  --workers-per-gpu N      Number of eval workers launched per GPU (default: 2)
  --device NAME            Torch device inside the policy (default: cuda)
  --mixed-precision MODE   no | fp16 | bf16 (default: bf16)
  --t5-dir PATH            T5 tokenizer/text encoder directory
  --dino-model NAME        Frozen DINO encoder name
  --vjepa-model NAME       Frozen VJEPA encoder name
  --replan-steps N         Replan window in executed actions
  --num-inference-steps N  Diffusion inference steps
  --seed N                 Evaluation seed
  --future-semantic-steps N
  --t5-max-length N        -1 disables truncation
  --use-proprio            Force-enable proprio
  --no-proprio             Force-disable proprio
  --joint-future-denoising Enable joint future denoising
  --no-joint-future-denoising Force action-only FastWAM-style inference
  --timing-enabled         Print timing metrics from the policy
  --video-log
  --no-video-log
  --skip-get-obs-within-replan
  --no-skip-get-obs-within-replan
  --skip-expert-check      Debug only. Changes scene selection and instructions.
  --no-skip-expert-check   Require expert success (default).
  --skip-completed         Continue a matching run with --out-dir
  --no-skip-completed
  -h, --help               Show this help

Common environment overrides:
  CKPT, OUT_DIR, TASKS, CONFIG_NAME, TASK_CONFIG, INSTRUCTION_TYPE,
  NUM_EPISODES, ROBOTWIN_ROOT, GPU_ID, GPU_IDS, WORKERS_PER_GPU, DEVICE, MIXED_PRECISION, T5_DIR,
  DINO_MODEL, VJEPA_MODEL, REPLAN_STEPS, NUM_INFERENCE_STEPS, SEED,
  FUTURE_SEMANTIC_STEPS, T5_MAX_LENGTH, USE_PROPRIO,
  JOINT_FUTURE_DENOISING, TIMING_ENABLED, SKIP_GET_OBS_WITHIN_REPLAN,
  SKIP_EXPERT_CHECK, SKIP_COMPLETED
EOF
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
source "$ROOT_DIR/scripts/runtime.sh"

parse_gpu_ids() {
    local raw="$1"
    raw="${raw//,/ }"
    read -r -a _gpu_parts <<< "$raw"
    for gpu in "${_gpu_parts[@]}"; do
        [[ -n "$gpu" ]] || continue
        if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
            echo "Invalid GPU id: $gpu" >&2
            return 1
        fi
        printf '%s\n' "$gpu"
    done
}

task_result_exists() {
    local out_dir="$1"
    local task_name="$2"
    local target_episodes="$3"
    local episode_dir="$out_dir/$task_name/episodes"
    local episode_idx
    local episode_file

    # A task summary may be written after a partial/interrupted run, so it is
    # not evidence that the requested evaluation is complete.  Only regard a
    # task as complete when its per-episode records form a contiguous prefix
    # [0, target_episodes).  This is also the resume invariant used by
    # run_local_eval_policy().
    [[ "$target_episodes" =~ ^[1-9][0-9]*$ ]] || {
        echo "Invalid target episode count: $target_episodes" >&2
        return 1
    }
    [[ -d "$episode_dir" && -s "$out_dir/$task_name/result.json" ]] || return 1

    for ((episode_idx = 0; episode_idx < target_episodes; episode_idx++)); do
        printf -v episode_file '%s/episode_%05d.json' "$episode_dir" "$episode_idx"
        [[ -f "$episode_file" ]] || return 1
    done
}

worker_results_complete() {
    local out_dir="$1"
    local target_episodes="$2"
    shift 2
    local task_name
    for task_name in "$@"; do
        if ! task_result_exists "$out_dir" "$task_name" "$target_episodes"; then
            return 1
        fi
    done
    return 0
}

backfill_worker_summaries_from_logs() {
    local out_dir="$1"
    python3 - "$out_dir" <<'PY'
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

out_dir = Path(sys.argv[1]).expanduser().resolve()
logs_dir = out_dir / "logs"
if not logs_dir.is_dir():
    raise SystemExit(0)

pattern = re.compile(r"^=== \[(?P<worker>[^\]]+)\] RobotWin eval: (?P<task>\S+) ===$")
tasks_by_worker: dict[str, list[str]] = OrderedDict()

for log_path in sorted(logs_dir.glob("*.log")):
    worker = log_path.stem
    seen: set[str] = set()
    ordered_tasks: list[str] = []
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = pattern.match(line.strip())
            if not match:
                continue
            task_name = match.group("task")
            if task_name in seen:
                continue
            seen.add(task_name)
            ordered_tasks.append(task_name)
    if ordered_tasks:
        tasks_by_worker[worker] = ordered_tasks

for worker, task_names in tasks_by_worker.items():
    summary_path = out_dir / f"{worker}_summary.json"
    if summary_path.exists():
        continue

    payload: list[dict] = []
    missing = False
    for task_name in task_names:
        result_path = out_dir / task_name / "result.json"
        if not result_path.is_file():
            missing = True
            break
        payload.append(json.loads(result_path.read_text(encoding="utf-8")))

    if missing or not payload:
        continue

    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Backfilled worker summary: {summary_path}")
PY
}

write_eval_summary() {
    local out_dir="$1"
    python3 - "$out_dir" "$SKIP_EXPERT_CHECK" "${REQUESTED_TASKS[@]}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path


def format_duration(total_seconds: int) -> str:
    total_seconds = max(int(total_seconds), 0)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    if minutes > 0:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


out_dir = Path(sys.argv[1]).expanduser().resolve()
task_results: list[dict] = []
for task in sorted(set(sys.argv[3:])):
    result_path = out_dir / task / "result.json"
    task_results.append(json.loads(result_path.read_text(encoding="utf-8")))

if not task_results:
    raise SystemExit(0)

worker_summaries = sorted(p.name for p in out_dir.glob("gpu*_summary.json"))
total_successes = sum(int(item.get("successes", 0)) for item in task_results)
total_episodes = sum(int(item.get("eval_num_episodes", 0)) for item in task_results)
task_count = len(task_results)
runtime_start_ts_raw = os.environ.get("EVAL_SUMMARY_START_TS", "").strip()
runtime_start_iso = os.environ.get("EVAL_SUMMARY_START_ISO", "").strip() or None
runtime_end_ts = int(time.time())
runtime_end_iso = time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(runtime_end_ts))

try:
    runtime_start_ts = int(float(runtime_start_ts_raw))
except ValueError:
    runtime_start_ts = runtime_end_ts

total_runtime_seconds = max(runtime_end_ts - runtime_start_ts, 0)

payload = {
    "expert_check": sys.argv[2] != "1",
    "task_count": task_count,
    "total_successes": total_successes,
    "total_episodes": total_episodes,
    "overall_success_rate": (float(total_successes) / float(total_episodes)) if total_episodes > 0 else 0.0,
    "mean_task_success_rate": sum(float(item.get("success_rate", 0.0)) for item in task_results) / float(task_count),
    "eval_start_timestamp": runtime_start_ts,
    "eval_start_time": runtime_start_iso,
    "eval_end_timestamp": runtime_end_ts,
    "eval_end_time": runtime_end_iso,
    "total_runtime_seconds": total_runtime_seconds,
    "total_runtime_human": format_duration(total_runtime_seconds),
    "worker_summary_count": len(worker_summaries),
    "worker_summaries": worker_summaries,
    "task_results": task_results,
}

summary_path = out_dir / "summary.json"
summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Wrote eval summary: {summary_path}")
print(f"Total runtime: {payload['total_runtime_human']} ({payload['total_runtime_seconds']}s)")
PY
}

CKPT="${CKPT:-}"
OUT_DIR="${OUT_DIR:-}"
TASKS="${TASKS:-adjust_bottle}"
CONFIG_NAME="${CONFIG_NAME:-iclr_robotwin_base}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
INSTRUCTION_TYPE="${INSTRUCTION_TYPE:-seen}"
NUM_EPISODES="${NUM_EPISODES:-50}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$ROOT/third_party/RoboTwin}"
GPU_ID="${GPU_ID:-0}"
GPU_IDS="${GPU_IDS:-}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
DEVICE="${DEVICE:-cuda}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
T5_DIR="${T5_DIR:-pretrained_weights/WAN22}"
DINO_MODEL="${DINO_MODEL:-facebook/dinov2-with-registers-large}"
VJEPA_MODEL="${VJEPA_MODEL:-vjepa2_1_vit_large_384}"
REPLAN_STEPS="${REPLAN_STEPS:-24}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
SEED="${SEED:-0}"
FUTURE_SEMANTIC_STEPS="${FUTURE_SEMANTIC_STEPS:-}"
T5_MAX_LENGTH="${T5_MAX_LENGTH:-}"
USE_PROPRIO="${USE_PROPRIO:-}"
JOINT_FUTURE_DENOISING="${JOINT_FUTURE_DENOISING:-}"
TIMING_ENABLED="${TIMING_ENABLED:-0}"
EVAL_VIDEO_LOG="${EVAL_VIDEO_LOG:-0}"
SKIP_GET_OBS_WITHIN_REPLAN="${SKIP_GET_OBS_WITHIN_REPLAN:-1}"
SKIP_EXPERT_CHECK="${SKIP_EXPERT_CHECK:-0}"
SKIP_COMPLETED="${SKIP_COMPLETED:-0}"

TASK_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --task)
            TASK_ARGS+=("$2")
            shift 2
            ;;
        --tasks)
            TASKS="$2"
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
        --config-name)
            CONFIG_NAME="$2"
            shift 2
            ;;
        --task-config)
            TASK_CONFIG="$2"
            shift 2
            ;;
        --instruction-type)
            INSTRUCTION_TYPE="$2"
            shift 2
            ;;
        --num-episodes)
            NUM_EPISODES="$2"
            shift 2
            ;;
        --robotwin-root)
            ROBOTWIN_ROOT="$2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        --gpu-ids)
            GPU_IDS="$2"
            shift 2
            ;;
        --workers-per-gpu)
            WORKERS_PER_GPU="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --mixed-precision)
            MIXED_PRECISION="$2"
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
        --replan-steps)
            REPLAN_STEPS="$2"
            shift 2
            ;;
        --num-inference-steps)
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --future-semantic-steps)
            FUTURE_SEMANTIC_STEPS="$2"
            shift 2
            ;;
        --t5-max-length)
            T5_MAX_LENGTH="$2"
            shift 2
            ;;
        --use-proprio)
            USE_PROPRIO=1
            shift
            ;;
        --no-proprio)
            USE_PROPRIO=0
            shift
            ;;
        --joint-future-denoising)
            JOINT_FUTURE_DENOISING=1
            shift
            ;;
        --no-joint-future-denoising)
            JOINT_FUTURE_DENOISING=0
            shift
            ;;
        --timing-enabled)
            TIMING_ENABLED=1
            shift
            ;;
        --video-log)
            EVAL_VIDEO_LOG=1
            shift
            ;;
        --no-video-log)
            EVAL_VIDEO_LOG=0
            shift
            ;;
        --skip-get-obs-within-replan)
            SKIP_GET_OBS_WITHIN_REPLAN=1
            shift
            ;;
        --no-skip-get-obs-within-replan)
            SKIP_GET_OBS_WITHIN_REPLAN=0
            shift
            ;;
        --skip-expert-check)
            SKIP_EXPERT_CHECK=1
            shift
            ;;
        --no-skip-expert-check)
            SKIP_EXPERT_CHECK=0
            shift
            ;;
        --skip-completed)
            SKIP_COMPLETED=1
            shift
            ;;
        --no-skip-completed)
            SKIP_COMPLETED=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

resolve_public_policy
[[ -f "$CKPT" ]] || { echo "Checkpoint not found: $CKPT" >&2; exit 2; }
[[ -f "$ROBOTWIN_ROOT/script/eval_policy.py" && -d "$ROBOTWIN_ROOT/assets/embodiments" ]] || {
    echo "Set ROBOTWIN_ROOT to a compatible RoboTwin 2.0 checkout with its assets installed." >&2
    exit 2
}
"$PYTHON" -m tools.check_runtime
mkdir -p pretrained_weights
flock pretrained_weights/.download.lock "$PYTHON" -m tools.prepare_weights text dino vjepa

TASK_ARRAY=()
if [[ ${#TASK_ARGS[@]} -gt 0 ]]; then
    TASK_ARRAY=("${TASK_ARGS[@]}")
elif [[ -n "$TASKS" ]]; then
    read -r -a TASK_ARRAY <<< "${TASKS//,/ }"
fi

if [[ ${#TASK_ARRAY[@]} -eq 0 ]]; then
    echo "At least one RobotWin task is required." >&2
    exit 2
fi

if [[ ${#TASK_ARRAY[@]} -eq 1 && "${TASK_ARRAY[0]}" == "all" ]]; then
    mapfile -t TASK_ARRAY < <(resolve_robotwin_tasks "$ROBOTWIN_ROOT")
fi

if [[ ${#TASK_ARRAY[@]} -eq 0 ]]; then
    echo "No valid RobotWin tasks found under: $ROBOTWIN_ROOT" >&2
    exit 1
fi

# Keep the full request for the final completeness check. TASK_ARRAY may be
# filtered below when --skip-completed is enabled.
REQUESTED_TASKS=("${TASK_ARRAY[@]}")

prepare_eval_output robotwin "$SKIP_COMPLETED" \
    "tasks=${REQUESTED_TASKS[*]}" "episodes=$NUM_EPISODES" "task_config=$TASK_CONFIG" \
    "instructions=$INSTRUCTION_TYPE" "skip_expert=$SKIP_EXPERT_CHECK" \
    "skip_obs=$SKIP_GET_OBS_WITHIN_REPLAN" "dtype=$MIXED_PRECISION" \
    "future_steps=$FUTURE_SEMANTIC_STEPS" "text_length=$T5_MAX_LENGTH" \
    "simulator=$ROBOTWIN_ROOT" "compile=${ROBOTWIN_COMPILE_INFER_ACTION:-1}"

# Check before filtering completed tasks so a debug run cannot enter a standard score.
"$PYTHON" - "$OUT_DIR" "$SKIP_EXPERT_CHECK" "${REQUESTED_TASKS[@]}" <<'PY'
import sys
from pathlib import Path
from evaluation.robotwin.run_robotwin_eval import _load_existing_episode_records

for task in sys.argv[3:]:
    _load_existing_episode_records(Path(sys.argv[1]) / task, expert_check=sys.argv[2] != "1")
PY

if [[ "$SKIP_COMPLETED" == "1" ]]; then
    FILTERED_TASKS=()
    SKIPPED_TASKS=()
    for task_name in "${TASK_ARRAY[@]}"; do
        if task_result_exists "$OUT_DIR" "$task_name" "$NUM_EPISODES"; then
            SKIPPED_TASKS+=("$task_name")
        else
            FILTERED_TASKS+=("$task_name")
        fi
    done
    if [[ ${#SKIPPED_TASKS[@]} -gt 0 ]]; then
        echo "Skip completed TASKS: ${SKIPPED_TASKS[*]}"
    fi
    TASK_ARRAY=("${FILTERED_TASKS[@]}")
fi

if [[ ${#TASK_ARRAY[@]} -eq 0 ]]; then
    echo "All requested RobotWin tasks are already completed under: $OUT_DIR"
    backfill_worker_summaries_from_logs "$OUT_DIR"
    if worker_results_complete "$OUT_DIR" "$NUM_EPISODES" "${REQUESTED_TASKS[@]}"; then
        write_eval_summary "$OUT_DIR"
    else
        echo "[robotwin] refusing to write summary: requested tasks are incomplete." >&2
        rm -f "$OUT_DIR/summary.json"
        exit 1
    fi
    exit 0
fi

echo "Resolved CKPT      : $CKPT"
echo "Resolved OUT_DIR   : $OUT_DIR"
echo "Resolved TASKS     : ${TASK_ARRAY[*]}"
echo "Resolved CONFIG    : $CONFIG_NAME"
echo "Resolved TASK_CFG  : $TASK_CONFIG"
echo "Resolved INST TYPE : $INSTRUCTION_TYPE"
echo "Resolved EPISODES  : $NUM_EPISODES"
echo "Resolved ROOT      : $ROBOTWIN_ROOT"
echo "Resolved VIDEO_LOG : $EVAL_VIDEO_LOG"
echo "Resolved SKIP_EXPERT: $SKIP_EXPERT_CHECK"
echo "Resolved SKIP_DONE : $SKIP_COMPLETED"
GPU_ARRAY=()
if [[ -n "$GPU_IDS" ]]; then
    mapfile -t GPU_ARRAY < <(parse_gpu_ids "$GPU_IDS")
else
    GPU_ARRAY=("$GPU_ID")
fi
if [[ ${#GPU_ARRAY[@]} -eq 0 ]]; then
    echo "No GPU ids resolved." >&2
    exit 2
fi
if [[ ! "$WORKERS_PER_GPU" =~ ^[1-9][0-9]*$ ]]; then
    echo "WORKERS_PER_GPU must be a positive integer, got: $WORKERS_PER_GPU" >&2
    exit 2
fi
echo "Resolved GPU_IDS   : ${GPU_ARRAY[*]}"
echo "Resolved W/GPU     : $WORKERS_PER_GPU"

declare -a SHARD_TASKS
declare -a WORKER_GPU_IDS
declare -a WORKER_TAGS
worker_slot_count=$(( ${#GPU_ARRAY[@]} * WORKERS_PER_GPU ))
for ((i = 0; i < worker_slot_count; i++)); do
    SHARD_TASKS[i]=""
    gpu_idx=$((i / WORKERS_PER_GPU))
    worker_idx=$((i % WORKERS_PER_GPU))
    WORKER_GPU_IDS[i]="${GPU_ARRAY[gpu_idx]}"
    if (( WORKERS_PER_GPU == 1 )); then
        WORKER_TAGS[i]="gpu${GPU_ARRAY[gpu_idx]}"
    else
        WORKER_TAGS[i]="gpu${GPU_ARRAY[gpu_idx]}_w${worker_idx}"
    fi
done
for idx in "${!TASK_ARRAY[@]}"; do
    shard_idx=$((idx % worker_slot_count))
    SHARD_TASKS[shard_idx]+=$'\n'"${TASK_ARRAY[idx]}"
done

mkdir -p "$OUT_DIR/logs"

PIDS=()
PID_LABELS=()
declare -a PID_TASKS
for idx in "${!WORKER_TAGS[@]}"; do
    gpu="${WORKER_GPU_IDS[idx]}"
    worker_tag="${WORKER_TAGS[idx]}"
    mapfile -t shard_array < <(printf '%s\n' "${SHARD_TASKS[idx]}" | sed '/^$/d')
    if [[ ${#shard_array[@]} -eq 0 ]]; then
        continue
    fi

    log_file="$OUT_DIR/logs/${worker_tag}.log"
    echo "[robotwin] launch ${worker_tag} tasks: ${shard_array[*]}"

    cmd=(
        python evaluation/robotwin/run_robotwin_eval_batch.py
        --robotwin-root "$ROBOTWIN_ROOT"
        --config "$ROOT/evaluation/robotwin/mot_policy/deploy_policy.yml"
        --worker-tag "$worker_tag"
    )
    for task_name in "${shard_array[@]}"; do
        cmd+=(--task "$task_name")
    done
    cmd+=(
        --overrides
        --ckpt_setting "$CKPT"
        --config_name "$CONFIG_NAME"
        --t5_dir "$T5_DIR"
        --seed "$SEED"
        --policy_name "mot_policy"
        --instruction_type "$INSTRUCTION_TYPE"
        --eval_num_episodes "$NUM_EPISODES"
        --eval_output_dir "$OUT_DIR"
        --device "$DEVICE"
        --mixed_precision "$MIXED_PRECISION"
        --dino_model "$DINO_MODEL"
        --vjepa_model "$VJEPA_MODEL"
        --replan_steps "$REPLAN_STEPS"
        --num_inference_steps "$NUM_INFERENCE_STEPS"
        --task_config "$TASK_CONFIG"
        --eval_video_log "$([[ "$EVAL_VIDEO_LOG" == "1" ]] && printf 'True' || printf 'False')"
        --skip_get_obs_within_replan "$([[ "$SKIP_GET_OBS_WITHIN_REPLAN" == "1" ]] && printf 'True' || printf 'False')"
        --skip_expert_check "$([[ "$SKIP_EXPERT_CHECK" == "1" ]] && printf 'True' || printf 'False')"
        --timing_enabled "$([[ "$TIMING_ENABLED" == "1" ]] && printf 'True' || printf 'False')"
    )
    if [[ -n "$FUTURE_SEMANTIC_STEPS" ]]; then
        cmd+=(--future_semantic_steps "$FUTURE_SEMANTIC_STEPS")
    fi
    if [[ -n "$T5_MAX_LENGTH" ]]; then
        cmd+=(--t5_max_length "$T5_MAX_LENGTH")
    fi
    if [[ "$USE_PROPRIO" == "1" ]]; then
        cmd+=(--use_proprio True)
    elif [[ "$USE_PROPRIO" == "0" ]]; then
        cmd+=(--use_proprio False)
    fi
    if [[ "$JOINT_FUTURE_DENOISING" == "1" ]]; then
        cmd+=(--joint_future_denoising True)
    elif [[ "$JOINT_FUTURE_DENOISING" == "0" ]]; then
        cmd+=(--joint_future_denoising False)
    fi

    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        export PYTHONUNBUFFERED=1
        "${cmd[@]}"
    ) >"$log_file" 2>&1 &
    PIDS+=("$!")
    PID_LABELS+=("$worker_tag")
    PID_TASKS+=("${shard_array[*]}")
done

if [[ ${#PIDS[@]} -eq 0 ]]; then
    echo "No worker processes were launched." >&2
    exit 1
fi

fail_count=0
for idx in "${!PIDS[@]}"; do
    pid="${PIDS[idx]}"
    label="${PID_LABELS[idx]}"
    read -r -a worker_tasks <<< "${PID_TASKS[idx]}"
    if ! wait "$pid"; then
        if worker_results_complete "$OUT_DIR" "$NUM_EPISODES" "${worker_tasks[@]}"; then
            echo "[robotwin] worker exited non-zero after writing all task results: ${label} (log: $OUT_DIR/logs/${label}.log)" >&2
        else
            echo "[robotwin] worker failed: ${label} (log: $OUT_DIR/logs/${label}.log)" >&2
            fail_count=$((fail_count + 1))
        fi
    else
        echo "[robotwin] worker finished: ${label} (log: $OUT_DIR/logs/${label}.log)"
    fi
done

if [[ "$fail_count" -ne 0 ]] || ! worker_results_complete "$OUT_DIR" "$NUM_EPISODES" "${REQUESTED_TASKS[@]}"; then
    # Do not leave a stale partial summary behind after a failed or interrupted
    # run. Per-task progress and result files remain available for resumption.
    rm -f "$OUT_DIR/summary.json"
    if [[ "$fail_count" -ne 0 ]]; then
        echo "[robotwin] ${fail_count} worker(s) failed; summary was not written." >&2
    else
        echo "[robotwin] requested tasks are incomplete; summary was not written." >&2
    fi
    exit 1
fi

backfill_worker_summaries_from_logs "$OUT_DIR"
write_eval_summary "$OUT_DIR"

echo "[robotwin] all tasks finished successfully."
