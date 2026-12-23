#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.robotwin.run_robotwin_eval import (
    _parse_bool_flag,
    expert_check_enabled,
    maybe_run_render_self_test,
    parse_override_pairs,
    prepare_robotwin_imports,
    resolve_config_path,
    run_local_eval_policy,
    validate_robotwin_imports,
)
POLICY_NAME = "mot_policy"


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_usr_arg_paths(usr_args: dict[str, Any], *, base: Path) -> dict[str, Any]:
    resolved = dict(usr_args)
    for key in ("ckpt_setting", "t5_dir", "eval_output_dir"):
        value = resolved.get(key)
        if value is None:
            continue
        resolved[key] = str(_resolve_path(str(value), base=base))
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RobotWin batch eval worker that loads the policy once and evaluates multiple tasks."
    )
    parser.add_argument("--robotwin-root", required=True, help="Path to RoboTwin root.")
    parser.add_argument("--config", required=True, help="Path to RoboTwin deploy yaml, relative to robotwin root or absolute.")
    parser.add_argument("--task", dest="tasks", action="append", required=True, help="RobotWin task name; repeatable.")
    parser.add_argument("--worker-tag", default="worker", help="Label used in worker logs and summary filenames.")
    parser.add_argument("--overrides", nargs=argparse.REMAINDER, help="Key/value pairs identical to RoboTwin script/eval_policy.py")
    return parser.parse_args()


def _build_task_args(
    usr_args: dict[str, Any],
    task_name: str,
    robotwin_eval,
    *,
    timestamp: str,
) -> tuple[dict[str, Any], dict[str, Any], Path, str | None]:
    task_config = usr_args["task_config"]
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args["task_name"] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = usr_args["ckpt_setting"]
    args["policy_name"] = usr_args["policy_name"]
    args["eval_video_log"] = _parse_bool_flag(
        usr_args.get("eval_video_log"), default=bool(args.get("eval_video_log", False))
    )

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(robotwin_eval.CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_name: str) -> str:
        robot_file = embodiment_types[embodiment_name]["file_path"]
        if robot_file is None:
            raise RuntimeError("No embodiment files")
        return robot_file

    with open(robotwin_eval.CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_config[head_camera_type]["h"]
    args["head_camera_w"] = camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
        embodiment_name = str(embodiment_type[0])
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])
    else:
        raise RuntimeError("embodiment items should be 1 or 3")

    args["left_embodiment_config"] = robotwin_eval.get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = robotwin_eval.get_embodiment_config(args["right_robot_file"])

    eval_output_root = usr_args.get("eval_output_dir")
    if eval_output_root:
        save_dir = Path(str(eval_output_root)).expanduser().resolve() / task_name
    else:
        save_dir = Path(f"eval_result/{task_name}/{usr_args['policy_name']}/{task_config}/{usr_args['ckpt_setting']}/{timestamp}")
    save_dir.mkdir(parents=True, exist_ok=True)

    video_size = None
    if args["eval_video_log"]:
        cfg = robotwin_eval.get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(cfg["w"]) + "x" + str(cfg["h"])
        args["eval_video_save_dir"] = save_dir

    return args, embodiment_types, save_dir, video_size


def _run_single_task(
    task_name: str,
    usr_args: dict[str, Any],
    model,
    robotwin_eval,
    *,
    robotwin_root: Path,
    timestamp: str,
) -> dict[str, Any]:
    instruction_type = usr_args["instruction_type"]
    args, _embodiment_types, save_dir, video_size = _build_task_args(
        usr_args,
        task_name,
        robotwin_eval,
        timestamp=timestamp,
    )

    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))
    print(
        "\033[94mHead Camera Config:\033[0m "
        + str(args["camera"]["head_camera_type"])
        + f", {args['camera']['collect_head_camera']}"
    )
    print(
        "\033[94mWrist Camera Config:\033[0m "
        + str(args["camera"]["wrist_camera_type"])
        + f", {args['camera']['collect_wrist_camera']}"
    )
    print(f"\033[94mEval Episodes:\033[0m {int(usr_args['eval_num_episodes'])}")
    print(f"\033[94mEval Output:\033[0m {save_dir}")
    print("\n==================================")

    task_env = robotwin_eval.class_decorator(task_name)
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = int(usr_args["seed"])
    st_seed = 100000 * (1 + seed)
    test_num = int(usr_args.get("eval_num_episodes", 100))
    st_seed, suc_num = run_local_eval_policy(
        robotwin_root=robotwin_root,
        usr_args=usr_args,
        robotwin_eval=robotwin_eval,
        task_name=task_name,
        task_env=task_env,
        env_args=args,
        model=model,
        st_seed=st_seed,
        test_num=test_num,
        video_size=video_size,
        instruction_type=instruction_type,
        save_dir=save_dir,
    )

    result_payload = {
        "timestamp": timestamp,
        "task_name": task_name,
        "task_config": usr_args["task_config"],
        "instruction_type": instruction_type,
        "expert_check": expert_check_enabled(usr_args),
        "ckpt_setting": usr_args["ckpt_setting"],
        "eval_num_episodes": test_num,
        "successes": int(suc_num),
        "success_rate": float(suc_num) / float(test_num) if test_num > 0 else 0.0,
        "save_dir": str(save_dir),
    }
    result_txt_path = save_dir / "_result.txt"
    with open(result_txt_path, "w", encoding="utf-8") as file:
        file.write(f"Timestamp: {timestamp}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        file.write(f"Successes: {suc_num}/{test_num}\n")
        file.write(f"Success Rate: {result_payload['success_rate']:.6f}\n")

    result_json_path = save_dir / "result.json"
    result_json_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    print(f"Data has been saved to {result_txt_path}")
    print(f"JSON summary saved to {result_json_path}")
    return result_payload


def _merge_worker_summary_records(existing: list[dict[str, Any]], new_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    index_by_task: dict[str, int] = {}

    for item in existing:
        if not isinstance(item, dict):
            continue
        task_name = str(item.get("task_name") or "").strip()
        if not task_name:
            continue
        index_by_task[task_name] = len(merged)
        merged.append(item)

    for item in new_items:
        if not isinstance(item, dict):
            continue
        task_name = str(item.get("task_name") or "").strip()
        if not task_name:
            continue
        if task_name in index_by_task:
            merged[index_by_task[task_name]] = item
        else:
            index_by_task[task_name] = len(merged)
            merged.append(item)

    return merged


def main() -> int:
    args = parse_args()

    robotwin_root = _resolve_path(args.robotwin_root, base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    config_path = resolve_config_path(args.config, robotwin_root)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        usr_args = yaml.safe_load(f)
    usr_args.update(parse_override_pairs(args.overrides))
    usr_args = _resolve_usr_arg_paths(usr_args, base=PROJECT_ROOT)
    if "policy_name" not in usr_args:
        raise KeyError("Missing required override/config key: policy_name")

    prepare_robotwin_imports(robotwin_root)
    validate_robotwin_imports()
    robotwin_eval = importlib.import_module("script.eval_policy")
    render_mod = importlib.import_module("test_render")

    maybe_run_render_self_test(render_mod.Sapien_TEST, default_skip=True)
    from evaluation.robotwin.mot_policy.deploy_policy import get_model

    # The runner's upstream decorator imports a module by policy name.
    sys.modules[POLICY_NAME] = importlib.import_module("evaluation.robotwin.mot_policy")
    model = get_model(usr_args)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results: list[dict[str, Any]] = []
    fail_count = 0
    for task_name in args.tasks:
        print(f"=== [{args.worker_tag}] RobotWin eval: {task_name} ===")
        try:
            results.append(
                _run_single_task(
                    task_name,
                    usr_args,
                    model,
                    robotwin_eval,
                    robotwin_root=robotwin_root,
                    timestamp=timestamp,
                )
            )
        except Exception:
            fail_count += 1
            raise

    eval_output_root = usr_args.get("eval_output_dir")
    if eval_output_root:
        summary_path = Path(str(eval_output_root)).expanduser().resolve() / f"{args.worker_tag}_summary.json"
        existing_results: list[dict[str, Any]] = []
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    existing_results = payload
            except Exception:
                existing_results = []
        merged_results = _merge_worker_summary_records(existing_results, results)
        summary_path.write_text(json.dumps(merged_results, indent=2), encoding="utf-8")
        print(f"Worker summary saved to {summary_path}")

    return 1 if fail_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
