#!/usr/bin/env python3
"""Convert RobotWin LeRobot v3.0 task-sharded datasets into v2.1 episode files.

This mirrors the structure used by `lerobot/datasets_libero`, producing per-episode:

  data/chunk-XXX/episode_XXXXXX.parquet
  videos/chunk-XXX/<video_key>/episode_XXXXXX.mp4
  meta/{info,tasks,episodes,episodes_stats}.jsonl

The source dataset may be one dataset root or a parent directory containing many
task/variant subdatasets such as:

  task_name/aloha-agilex_clean_50/
  task_name/aloha-agilex_randomized_500/
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


DATASET_VARIANT_ALIASES = {
    "mix": "mix",
    "mixed": "mix",
    "all": "mix",
    "both": "mix",
    "clean": "clean",
    "rand": "randomized",
    "random": "randomized",
    "randomized": "randomized",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert RobotWin LeRobot v3.0 dataset roots into v2.1 episode-based roots."
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help="One LeRobot dataset root or a parent directory containing many subdatasets.",
    )
    parser.add_argument(
        "--dest-root",
        required=True,
        help="Output root. In multi-dataset mode, relative task/variant structure is mirrored under it.",
    )
    parser.add_argument(
        "--dataset-variant",
        default="mix",
        choices=["mix", "clean", "randomized"],
        help="Filter multi-level dataset roots by clean/randomized keyword.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Episodes per chunk in the converted v2.1 dataset. Defaults to source chunks_size.",
    )
    parser.add_argument(
        "--video-codec",
        default="libx264",
        help="FFmpeg video codec used for per-episode clips. Default: libx264.",
    )
    parser.add_argument(
        "--video-crf",
        type=int,
        default=18,
        help="FFmpeg CRF used for per-episode clips when re-encoding. Default: 18.",
    )
    parser.add_argument(
        "--video-preset",
        default="veryfast",
        help="FFmpeg preset for re-encoding. Default: veryfast.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Parallel video trimming workers per dataset. Default: 8.",
    )
    parser.add_argument(
        "--ffmpeg-threads",
        type=int,
        default=1,
        help="Threads used by each ffmpeg subprocess. Lower values work better with many workers. Default: 1.",
    )
    parser.add_argument(
        "--max-datasets",
        type=int,
        default=None,
        help="Optional limit for testing on the first N discovered subdatasets.",
    )
    parser.add_argument(
        "--max-episodes-per-dataset",
        type=int,
        default=None,
        help="Optional episode cap per dataset for testing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete each destination dataset root first if it already exists.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
        f.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def discover_source_datasets(root: Path) -> list[Path]:
    if (root / "meta" / "info.json").is_file():
        return [root.resolve()]
    datasets = sorted(path.parent.parent.resolve() for path in root.rglob("meta/info.json"))
    unique: list[Path] = []
    seen: set[Path] = set()
    for dataset in datasets:
        if dataset not in seen:
            seen.add(dataset)
            unique.append(dataset)
    return unique


def normalize_dataset_variant(value: str) -> str:
    key = str(value or "mix").strip().lower()
    if key not in DATASET_VARIANT_ALIASES:
        raise ValueError(
            f"Unsupported dataset_variant={value!r}. Expected one of {sorted(DATASET_VARIANT_ALIASES)}"
        )
    return DATASET_VARIANT_ALIASES[key]


def dataset_matches_variant(dataset_root: Path, variant: str) -> bool:
    normalized = normalize_dataset_variant(variant)
    if normalized == "mix":
        return True
    lowered = dataset_root.name.lower()
    if normalized == "clean":
        return "clean" in lowered
    return "randomized" in lowered or "random" in lowered


def filter_datasets_by_variant(dataset_roots: list[Path], variant: str) -> list[Path]:
    normalized = normalize_dataset_variant(variant)
    if normalized == "mix":
        return dataset_roots
    selected = [root for root in dataset_roots if dataset_matches_variant(root, normalized)]
    if not selected:
        raise ValueError(f"dataset_variant={normalized!r} matched no datasets under the provided source root.")
    return selected


def ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_episodes(directory: Path) -> pd.DataFrame:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode parquet under {directory}")
    rows = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    rows = rows.sort_values("episode_index").reset_index(drop=True)
    if rows["episode_index"].tolist() != list(range(len(rows))):
        raise ValueError(f"Missing or duplicate episode indices under {directory}")
    # LeRobot stores global frame offsets, but iloc is relative to one data file.
    files = rows.groupby(["data/chunk_index", "data/file_index"])
    rows["file_start"] = files["dataset_from_index"].transform("min")
    return rows


def load_tasks_table(tasks_path: Path) -> tuple[OrderedDict[int, str], OrderedDict[str, int]]:
    df = pd.read_parquet(tasks_path)
    df = df.reset_index().rename(columns={"index": "task"})
    if "task" not in df.columns or "task_index" not in df.columns:
        raise ValueError(f"Unexpected tasks.parquet schema at {tasks_path}: columns={list(df.columns)}")

    task_by_index: OrderedDict[int, str] = OrderedDict()
    index_by_task: OrderedDict[str, int] = OrderedDict()
    for row in df.sort_values("task_index").itertuples(index=False):
        task_index = int(getattr(row, "task_index"))
        task = str(getattr(row, "task"))
        task_by_index[task_index] = task
        index_by_task[task] = task_index
    return task_by_index, index_by_task


def extract_episode_stats(row: pd.Series) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for column, value in row.items():
        if not column.startswith("stats/"):
            continue
        _, feature_key, stat_name = column.split("/", 2)
        feature_stats = stats.setdefault(feature_key, {})
        feature_stats[stat_name] = value
    return stats


def maybe_to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): maybe_to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [maybe_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return maybe_to_jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def build_output_info(
    template: dict[str, Any],
    *,
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    total_videos: int,
    chunk_size: int,
    video_codec: str,
) -> dict[str, Any]:
    out = copy.deepcopy(template)
    out["codebase_version"] = "v2.1"
    out["total_episodes"] = total_episodes
    out["total_frames"] = total_frames
    out["total_tasks"] = total_tasks
    out["total_videos"] = total_videos
    out["total_chunks"] = int(math.ceil(total_episodes / chunk_size)) if total_episodes > 0 else 0
    out["chunks_size"] = chunk_size
    out["splits"] = {"train": f"0:{total_episodes}"}
    out["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    out["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    for feature in out.get("features", {}).values():
        if isinstance(feature, dict) and feature.get("dtype") == "video":
            feature.setdefault("info", {})
            feature["info"]["video.codec"] = str(video_codec)
    return out


def trim_video(
    src: Path,
    dst: Path,
    start_sec: float,
    end_sec: float,
    codec: str,
    crf: int,
    preset: str,
    ffmpeg_threads: int,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.0, float(end_sec) - float(start_sec))
    if duration <= 0:
        raise ValueError(f"Invalid video trim range: start={start_sec}, end={end_sec}, src={src}")
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("RoboTwin video conversion requires ffmpeg on PATH")
    cmd = [
        executable,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-threads",
        str(max(1, int(ffmpeg_threads))),
        "-ss",
        f"{start_sec:.6f}",
        "-t",
        f"{duration:.6f}",
        "-i",
        str(src),
        "-an",
        "-c:v",
        codec,
        "-preset",
        preset,
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def run_trim_jobs(
    trim_jobs: list[dict[str, Any]],
    *,
    codec: str,
    crf: int,
    preset: str,
    ffmpeg_threads: int,
    num_workers: int,
) -> None:
    if not trim_jobs:
        return
    max_workers = max(1, int(num_workers))
    if max_workers == 1:
        for job in tqdm(trim_jobs, desc="trim_videos", dynamic_ncols=True):
            trim_video(
                src=job["src"],
                dst=job["dst"],
                start_sec=job["start_sec"],
                end_sec=job["end_sec"],
                codec=codec,
                crf=crf,
                preset=preset,
                ffmpeg_threads=ffmpeg_threads,
            )
        return

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(
                trim_video,
                job["src"],
                job["dst"],
                job["start_sec"],
                job["end_sec"],
                codec,
                crf,
                preset,
                ffmpeg_threads,
            )
            for job in trim_jobs
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="trim_videos", dynamic_ncols=True):
            fut.result()


def build_source_video_path(dataset_root: Path, video_key: str, chunk_index: int, file_index: int) -> Path:
    return dataset_root / "videos" / video_key / f"chunk-{int(chunk_index):03d}" / f"file-{int(file_index):03d}.mp4"


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_root).expanduser().resolve()
    dest_root = Path(args.dest_root).expanduser().resolve()

    dataset_roots = discover_source_datasets(source_root)
    dataset_roots = filter_datasets_by_variant(dataset_roots, args.dataset_variant)
    if args.max_datasets is not None:
        dataset_roots = dataset_roots[: args.max_datasets]
    if not dataset_roots:
        raise FileNotFoundError(f"No source datasets found under {source_root}")

    print(f"source_root  : {source_root}")
    print(f"dest_root    : {dest_root}")
    print(f"variant      : {args.dataset_variant}")
    print(f"datasets     : {len(dataset_roots)}")

    for dataset_id, dataset_root in enumerate(dataset_roots, start=1):
        rel = dataset_root.relative_to(source_root) if dataset_root != source_root else Path(".")
        out_root = dest_root / rel
        ensure_empty_dir(out_root, overwrite=args.overwrite)
        (out_root / "data").mkdir(parents=True, exist_ok=True)
        (out_root / "videos").mkdir(parents=True, exist_ok=True)
        (out_root / "meta").mkdir(parents=True, exist_ok=True)

        info = load_json(dataset_root / "meta" / "info.json")
        chunk_size = int(args.chunk_size or info["chunks_size"])
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")

        episodes_df = read_episodes(dataset_root / "meta" / "episodes")
        if args.max_episodes_per_dataset is not None:
            episodes_df = episodes_df.iloc[: args.max_episodes_per_dataset].copy()

        tasks_path = dataset_root / "meta" / "tasks.parquet"
        task_by_index, index_by_task = load_tasks_table(tasks_path)

        video_keys = [
            key for key, value in info["features"].items()
            if isinstance(value, dict) and value.get("dtype") == "video"
        ]
        source_data_cache: dict[tuple[int, int], pd.DataFrame] = {}

        episodes_jsonl: list[dict[str, Any]] = []
        episodes_stats_jsonl: list[dict[str, Any]] = []
        trim_jobs: list[dict[str, Any]] = []
        total_frames = 0

        print(
            f"[{dataset_id}/{len(dataset_roots)}] {dataset_root}: "
            f"episodes={len(episodes_df)} chunk_size={chunk_size} video_keys={video_keys} "
            f"workers={args.num_workers} ffmpeg_threads={args.ffmpeg_threads}"
        )

        for _, row in episodes_df.iterrows():
            episode_index = int(row["episode_index"])
            episode_chunk = episode_index // chunk_size
            length = int(row["length"])
            total_frames += length

            data_chunk_index = int(row["data/chunk_index"])
            data_file_index = int(row["data/file_index"])
            data_cache_key = (data_chunk_index, data_file_index)
            if data_cache_key not in source_data_cache:
                src_data = dataset_root / "data" / f"chunk-{data_chunk_index:03d}" / f"file-{data_file_index:03d}.parquet"
                source_data_cache[data_cache_key] = pd.read_parquet(src_data)
            data_df = source_data_cache[data_cache_key]

            start = int(row["dataset_from_index"]) - int(row["file_start"])
            end = int(row["dataset_to_index"]) - int(row["file_start"])
            episode_df = data_df.iloc[start:end].copy().reset_index(drop=True)
            if len(episode_df) != length or (
                "episode_index" in episode_df and not episode_df["episode_index"].eq(episode_index).all()
            ):
                raise ValueError(f"Invalid data slice for episode {episode_index} in {dataset_root}")
            episode_df["episode_index"] = episode_index
            if "frame_index" in episode_df.columns:
                episode_df["frame_index"] = range(len(episode_df))
            if "index" in episode_df.columns:
                episode_df["index"] = range(len(episode_df))

            dst_parquet = out_root / "data" / f"chunk-{episode_chunk:03d}" / f"episode_{episode_index:06d}.parquet"
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            episode_df.to_parquet(dst_parquet, index=False)

            raw_tasks = row["tasks"]
            tasks = [] if raw_tasks is None else [str(task) for task in raw_tasks]
            if not tasks:
                primary_task_index = int(row["stats/task_index/min"][0])
                primary_task = task_by_index.get(primary_task_index)
                if primary_task is None:
                    raise ValueError(f"No task text found for task_index={primary_task_index} in {dataset_root}")
                tasks = [primary_task]

            episodes_jsonl.append(
                {
                    "episode_index": episode_index,
                    "tasks": tasks,
                    "length": length,
                }
            )

            stats_payload = {
                feature_key: {stat_name: maybe_to_jsonable(stat_value) for stat_name, stat_value in feature_stats.items()}
                for feature_key, feature_stats in extract_episode_stats(row).items()
            }
            episodes_stats_jsonl.append(
                {
                    "episode_index": episode_index,
                    "stats": stats_payload,
                }
            )

            for video_key in video_keys:
                chunk_col = f"videos/{video_key}/chunk_index"
                file_col = f"videos/{video_key}/file_index"
                start_col = f"videos/{video_key}/from_timestamp"
                end_col = f"videos/{video_key}/to_timestamp"
                src_video = build_source_video_path(
                    dataset_root,
                    video_key,
                    int(row[chunk_col]),
                    int(row[file_col]),
                )
                dst_video = out_root / "videos" / f"chunk-{episode_chunk:03d}" / video_key / f"episode_{episode_index:06d}.mp4"
                trim_jobs.append(
                    {
                        "src": src_video,
                        "dst": dst_video,
                        "start_sec": float(row[start_col]),
                        "end_sec": float(row[end_col]),
                    }
                )

        run_trim_jobs(
            trim_jobs,
            codec=args.video_codec,
            crf=args.video_crf,
            preset=args.video_preset,
            ffmpeg_threads=args.ffmpeg_threads,
            num_workers=args.num_workers,
        )

        tasks_jsonl = [
            {"task_index": int(task_index), "task": str(task_text)}
            for task_index, task_text in task_by_index.items()
        ]
        write_jsonl(out_root / "meta" / "tasks.jsonl", tasks_jsonl)
        write_jsonl(out_root / "meta" / "episodes.jsonl", episodes_jsonl)
        write_jsonl(out_root / "meta" / "episodes_stats.jsonl", episodes_stats_jsonl)

        output_info = build_output_info(
            info,
            total_episodes=len(episodes_jsonl),
            total_frames=total_frames,
            total_tasks=len(task_by_index),
            total_videos=len(episodes_jsonl) * len(video_keys),
            chunk_size=chunk_size,
            video_codec=args.video_codec,
        )
        write_json(out_root / "meta" / "info.json", output_info)
        print(f"  wrote: {out_root}")


if __name__ == "__main__":
    main()
