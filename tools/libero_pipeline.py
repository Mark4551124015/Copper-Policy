"""Validate the LIBERO training run and summarize benchmark results."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

COUNTS = {"libero_10": 2519, "libero_goal": 2591, "libero_spatial": 2402, "libero_object": 2518}


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def checkpoint(run):
    import torch
    info = read(run / "run_info.json")
    meta = read(run / "latest_checkpoint.json")
    path = Path(meta["checkpoint"]).resolve()
    if (info["config_key"] != "iclr_libero_base" or info["num_steps"] != 32550
            or info["lr_ema_schedule_steps"] != 40687.5 or info["lr_ema_warmup_steps"] != 1000
            or meta["step"] != 32550 or meta["epoch"] != 15
            or path != (run / "checkpoints/checkpoint_step_32550.pt").resolve()):
        raise ValueError(f"Unexpected training run or checkpoint: {meta}")
    payload = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if (payload["step"] != 32550 or not payload["state_dict"]
            or payload["model_config"]["action_dim"] != 7
            or not payload["config_overrides"].get("checkpoint_normalization")):
        raise ValueError("Incomplete or incorrect policy checkpoint")
    rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != 32550 or any(
        row["step"] != i or not all(math.isfinite(row[k]) for k in
            ("loss", "action_loss", "future_loss", "lr", "grad_norm"))
        for i, row in enumerate(rows, 1)
    ):
        raise ValueError("Incomplete, non-contiguous or non-finite training metrics")
    write(run / "loss_windows.json", {str(end): {
        k: mean(row[k] for row in rows[end-100:end]) for k in ("loss", "action_loss", "future_loss", "grad_norm")
    } for end in (100, 1000, 10000, 20000, 32550)})
    print(path)


def report(root, plus):
    trials = 1 if plus else 50
    summary = read(root / "summary.json")
    stats = summary["suite_stats"]
    if set(stats) != set(COUNTS):
        raise ValueError(f"Unexpected suites in {root}")
    result = {}
    for suite, count in COUNTS.items():
        tasks = count if plus else 10
        seen = set()
        wins = 0
        for path in (root / suite / "_parts").glob("*_results.json"):
            part = read(path)
            task = part["task_id"]
            indices = part["success_episodes"] + part["failure_episodes"]
            if (part["task_suite"] != suite or not 0 <= task < tasks
                    or sorted(indices) != sorted(part["episode_indices"])
                    or len(indices) != part["total_episodes"] or len(part["success_episodes"]) != part["successes"]):
                raise ValueError(f"Inconsistent result: {path}")
            for index in indices:
                if not 0 <= index < trials or (task, index) in seen:
                    raise ValueError(f"Duplicate or out-of-range episode: {path}, {index}")
                seen.add((task, index))
            wins += part["successes"]
        s = stats[suite]
        if (len(seen) != tasks * trials or s["tasks"] != tasks
                or s["trials"] != len(seen) or s["successes"] != wins):
            raise ValueError(f"Incomplete or inconsistent {suite}: {len(seen)}/{tasks*trials}")
        result[suite] = dict(successes=wins, episodes=len(seen), percent=100*wins/len(seen))
    total = sum(v["episodes"] for v in result.values())
    wins = sum(v["successes"] for v in result.values())
    report = dict(successes=wins, episodes=total, percent=100*wins/total)
    if plus:
        groups = summary["perturbation_stats"]
        if (len(groups) != 7 or sum(g["trials"] for g in groups.values()) != total
                or sum(g["successes"] for g in groups.values()) != wins):
            raise ValueError("Incomplete LIBERO-Plus perturbation scores")
        report["perturbations"] = {
            k: dict(successes=g["successes"], episodes=g["trials"], percent=g["success_rate"])
            for k, g in groups.items()
        }
    else:
        report["suites"] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["checkpoint", "report"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.stage == "checkpoint":
        checkpoint(args.root)
    elif args.stage == "report":
        summary = {k: report(args.root / k, k == "libero_plus") for k in ("libero", "libero_plus")}
        write(args.root / "performance.json", summary)
        print(json.dumps(summary, indent=2))
