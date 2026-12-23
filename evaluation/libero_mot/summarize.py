#!/usr/bin/env python3
"""Summarize LIBERO evaluation results produced by eval_libero.py.

Usage:
    python evaluation/libero_mot/summarize.py --out-dir outputs/libero/my_run
    python evaluation/libero_mot/summarize.py --out-dir outputs/libero/my_run --suite libero_spatial
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


SUITE_NAMES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]


def _suite_result_files(suite_dir: Path) -> list[Path]:
    parts_dir = suite_dir / "_parts"
    if parts_dir.exists():
        return sorted(parts_dir.glob("*_results.json"))
    return sorted(suite_dir.glob("*_results.json"))


def _write_task_aggregates(out_dir: Path, task_results: dict) -> list[Path]:
    written_paths = []
    for result in task_results.values():
        suite_dir = out_dir / result["suite"]
        suite_dir.mkdir(parents=True, exist_ok=True)
        aggregate_path = suite_dir / f"task{result['task_id']}_results.json"
        with open(aggregate_path, "w") as f:
            json.dump(result, f, indent=2)
        written_paths.append(aggregate_path)
    return written_paths


def collect_results(out_dir: Path, suites: list, task_filter: dict[str, set[int]] | None = None):
    """Scan output directory and return per-task results."""
    task_results = {}
    seen = set()
    global_start = None
    global_end = None

    for suite in suites:
        suite_dir = out_dir / suite
        if not suite_dir.exists():
            continue
        result_files = _suite_result_files(suite_dir)
        for fname in result_files:
            with open(fname) as f:
                r = json.load(f)
            task_id = r.get("task_id")
            if task_id is None:
                task_id = int(fname.stem.rsplit("_task", 1)[1].split("_", 1)[0])
            if task_filter is not None and task_id not in task_filter.get(suite, set()):
                continue
            indices = r.get("episode_indices", r.get("success_episodes", []) + r.get("failure_episodes", []))
            if indices and (len(indices) != r["total_episodes"] or len(set(indices)) != len(indices)):
                raise ValueError(f"Invalid episode indices in {fname}")
            for index in indices:
                identity = (suite, task_id, index)
                if identity in seen:
                    raise ValueError(f"Duplicate episode {identity} in {fname}")
                seen.add(identity)
            key = f"{suite}_{task_id}"
            if key not in task_results:
                task_results[key] = {
                    "suite": suite,
                    "task_id": task_id,
                    "task_description": r.get("task_description", ""),
                    "successes": 0,
                    "total_episodes": 0,
                    "success_rate": 0.0,
                    "duration": 0.0,
                    "success_episodes": [],
                    "failure_episodes": [],
                }
            task_results[key]["successes"] += r["successes"]
            task_results[key]["total_episodes"] += r["total_episodes"]
            task_results[key]["duration"] += r.get("duration", 0.0)
            task_results[key]["success_episodes"].extend(r.get("success_episodes", []))
            task_results[key]["failure_episodes"].extend(r.get("failure_episodes", []))
            task_results[key]["success_rate"] = (
                task_results[key]["successes"] / max(task_results[key]["total_episodes"], 1) * 100
            )
            start_time = r.get("start_time")
            end_time = r.get("end_time")
            if start_time:
                parsed = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
                global_start = parsed if global_start is None else min(global_start, parsed)
            if end_time:
                parsed = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
                global_end = parsed if global_end is None else max(global_end, parsed)

    for r in task_results.values():
        r["success_episodes"] = sorted(set(r["success_episodes"]))
        r["failure_episodes"] = sorted(set(r["failure_episodes"]))
    return task_results, global_start, global_end


def aggregate_single_task(out_dir: Path, suite: str, task_id: int) -> Path | None:
    task_results, _, _ = collect_results(out_dir, [suite], task_filter={suite: {task_id}})
    if not task_results:
        return None
    written = _write_task_aggregates(out_dir, task_results)
    return written[0] if written else None


def read_classification(path: Path):
    """LIBERO-Plus uses one-based IDs in the official classification file."""
    groups = {}
    for suite, entries in json.loads(path.read_text()).items():
        indexed = {int(e["id"]) - 1: e for e in entries}
        if len(indexed) != len(entries) or set(indexed) != set(range(len(entries))):
            raise ValueError(f"Invalid task IDs for {suite} in {path}")
        groups[suite] = [indexed[i] for i in range(len(entries))]
    return groups


def _categories(out_dir, suites, classification):
    if classification:
        return {name: [item["category"] for item in rows]
                for name, rows in read_classification(classification).items()}
    snapshot = out_dir / "plus_categories.json"
    if snapshot.is_file():
        return json.loads(snapshot.read_text())
    for suite in suites:
        settings = out_dir / suite / "evaluation_settings.json"
        if settings.exists() and json.loads(settings.read_text()).get("backend") == "libero-plus":
            raise ValueError("Missing Plus categories. Pass --classification PATH/to/task_classification.json")
    return None


def _score(rows):
    wins = sum(r["successes"] for r in rows)
    trials = sum(r["total_episodes"] for r in rows)
    return dict(tasks=len(rows), successes=wins, trials=trials,
                success_rate=100 * wins / max(trials, 1),
                total_time=sum(r["duration"] for r in rows), max_time=max(r["duration"] for r in rows))


def print_summary(out_dir: Path, suites: list, classification=None):
    tasks, start, end = collect_results(out_dir, suites)
    if not tasks:
        print(f"No results found in {out_dir}")
        return
    categories = _categories(out_dir, suites, classification)
    groups = defaultdict(list)
    by_suite = defaultdict(list)
    for result in tasks.values():
        suite, task_id = result["suite"], result["task_id"]
        by_suite[suite].append(result)
        if categories is not None:
            if not 0 <= task_id < len(categories.get(suite, ())):
                raise ValueError(f"Unclassified Plus task {suite}:{task_id}")
            result["perturbation"] = categories[suite][task_id]
            groups[result["perturbation"]].append(result)

    # Suite counts remain available for coverage checks. Plus scores span all source suites.
    stats = {k: _score(v) for k, v in by_suite.items()}
    scores = {name: _score(group) for name, group in sorted(groups.items())} if groups else stats
    overall = _score(tasks.values())
    overall.update(
        avg_success_rate=overall["success_rate"],  # compatibility field, episode-weighted
        num_suites=len(stats),
        start_time=str(start) if start else None,
        end_time=str(end) if end else None,
        wall_time_seconds=max((end - start).total_seconds(), 0) if start and end else None,
    )
    summary = dict(suite_stats=stats, overall=overall, task_results=tasks,
                   rate_units="percent", aggregation="total_successes / total_trials")
    if groups:
        summary["perturbation_stats"] = scores
    _write_task_aggregates(out_dir, tasks)
    path = out_dir / "summary.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(path)
    print("\n=== Evaluation Summary ===")
    with (out_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["perturbation" if groups else "suite", "successes", "trials",
                         "success_rate", "avg_time_s", "max_time_s"])
        for name, score in [*scores.items(), ("overall", overall)]:
            wins, trials = score["successes"], score["trials"]
            rate = f"{score['success_rate']:.2f}"
            print(f"{name:<24} {wins:>6}/{trials:<6} {rate}%")
            writer.writerow([name, wins, trials, rate, round(score["total_time"] / score["tasks"], 1),
                             round(score["max_time"], 1)])
    print(f"Summary written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Summarize eval_libero.py results")
    parser.add_argument("--out-dir", required=True, help="Root output directory")
    parser.add_argument(
        "--suite", nargs="+", default=SUITE_NAMES,
        choices=SUITE_NAMES, help="Which suites to summarize (default: all)"
    )
    parser.add_argument("--classification", type=Path, help="Official task_classification.json for existing Plus runs")
    parser.add_argument("--task-id", type=int, default=None, help="Aggregate only one task id")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if args.task_id is not None:
        if len(args.suite) != 1:
            raise SystemExit("--task-id requires exactly one --suite value")
        aggregate_path = aggregate_single_task(out_dir, args.suite[0], args.task_id)
        if aggregate_path is None:
            raise SystemExit(
                f"No partial results found for suite={args.suite[0]} task_id={args.task_id} under {out_dir}"
            )
        print(f"Task aggregate written to {aggregate_path}")
        return
    print_summary(out_dir, args.suite, args.classification)


if __name__ == "__main__":
    main()
