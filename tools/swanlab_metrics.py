"""Stream rank-zero JSONL metrics to SwanLab in a separate, CPU-only process."""
import argparse
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
from contextlib import contextmanager

KEYS = {
    "loss": "loss/total", "action_loss": "loss/action", "future_loss": "loss/compact_future",
    "grad_norm": "grad_norm", "ema_decay": "ema_decay", "lr": "lr",
}


def enabled():
    return os.getenv("ENABLE_SWANLAB", "1").lower() not in {"0", "false", "no", "off"}


@contextmanager
def track_training(trainer):
    if trainer.rank != 0 or not enabled():
        yield
        return
    python = os.getenv("SWANLAB_PYTHON") or sys.executable
    try:
        proc = subprocess.Popen(
            [python, "-u", str(Path(__file__).resolve()), str(trainer.save_root), "--follow"],
            stdin=subprocess.PIPE, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    except OSError as exc:
        trainer.logger.warning("SwanLab unavailable (%s). Metrics remain in metrics.jsonl", exc)
        yield
        return
    status = b"crashed\n"
    try:
        yield
        status = b"success\n"
    finally:
        try:
            proc.communicate(status, timeout=90)
        except subprocess.TimeoutExpired:
            proc.terminate()
            trainer.logger.warning("SwanLab flush timed out. Local metrics.jsonl is preserved.")
        if proc.returncode:
            trainer.logger.warning("SwanLab exited with code %s. Check metrics.jsonl.", proc.returncode)


def settings():
    import swanlab
    return swanlab.Settings(
        interactive=False, terminal={"proxy_type": "none"},
        probe={"git": False, "requirements": False, "runtime": False, "hardware": False, "monitor": False},
    )


def run_config(folder):
    info = json.loads((folder / "run_info.json").read_text())
    model = json.loads((folder / "model_summary.json").read_text())["config"]
    # Only send recipe fields. Exclude dataset roots, paths and normalization tensors.
    config = {k: info[k] for k in ("config_key", "distributed_backend", "ipe", "ipe_scale",
              "num_steps", "lr_ema_schedule_steps", "lr_ema_warmup_steps", "lambda_compact_future") if k in info}
    config.update({k: model[k] for k in ("num_layers", "gradient_checkpointing_interval", "compact_num_tokens",
                   "compact_dim", "action_per_frame", "future_blocks", "future_pool_size", "num_views") if k in model})
    return config


def scalars(row):
    values = {name: row[k] for k, name in KEYS.items()}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f"Nonfinite metrics at step {row['step']}")
    return values


def eval_metrics(report):
    values = {}
    for bench in ("libero", "libero_plus"):
        data = report[bench]
        prefix = "eval/" + bench
        values[prefix + "/percent"] = data["percent"]
        values[prefix + "/episodes"] = data["episodes"]
        values[prefix + "/successes"] = data["successes"]
        groups = data["perturbations"] if bench == "libero_plus" else data["suites"]
        for name, stats in groups.items():
            values[prefix + "/" + name.lower().replace(" ", "_")] = stats["percent"]
    return values


def follow(folder, log):
    path = folder / "metrics.jsonl"
    pos, step = 0, 0
    finished = None
    while True:
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(pos)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row["step"] <= step:
                        raise ValueError("Non-monotonic training step")
                    step = row["step"]
                    log(scalars(row), step=step)
                    pos = stream.tell()
        if finished is not None:
            return finished, step
        if select.select([sys.stdin], [], [], 2)[0]:
            finished = "success" if sys.stdin.readline().strip() == "success" else "crashed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--eval-report", type=Path)
    args = parser.parse_args()
    if not enabled():
        return
    import swanlab
    folder = args.folder
    receipt = folder / "swanlab.json"
    config = run_config(folder)
    if args.follow:
        target = dict(project=os.getenv("SWANLAB_PROJ_NAME", "copper_opensource"),
                      workspace=os.getenv("SWANLAB_WORKSPACE") or None,
                      id=os.getenv("SWANLAB_RUN_ID") or None)
    else:
        record = json.loads(receipt.read_text())
        target = {key: record[key] for key in ("project", "workspace", "id")}
        if record.get("eval_logged"):
            return
    run = swanlab.init(**target, name=folder.name, config=config, public=False,
                       settings=settings(), resume=("allow" if target["id"] else "never") if args.follow else "must",
                       mode="online", on_online_error="raise", log_dir=str(folder / "swanlog"))
    print(f"[SwanLab] {run.url}", flush=True)
    try:
        if args.follow:
            record = {**target, "id": run.id, "url": str(run.url)}
            receipt.write_text(json.dumps(record, indent=2))
            status, step = follow(folder, swanlab.log)
            record.update(last_step=step, status=status)
        else:
            values = eval_metrics(json.loads(args.eval_report.read_text()))
            swanlab.log(values, step=config["num_steps"])
            record["eval_logged"] = True
            status = "success"
    except BaseException:
        swanlab.finish(state="crashed")
        raise
    swanlab.finish(state=status)
    receipt.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
