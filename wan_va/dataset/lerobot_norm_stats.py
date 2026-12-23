"""Root-level normalization statistics for local LeRobot v2.1 datasets.

The writer deliberately operates on parquet data rather than ``meta/stats``:
LeRobot's metadata contains min/max/mean/std but not the percentile bounds
needed by q01/q99 normalization.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_STATS_FILENAME = "global_stats.json"
FEATURE_COLUMNS = ("action", "observation.state")


def discover_lerobot_v21_subsets(dataset_root: str | Path) -> list[Path]:
    """Return a direct dataset root or every nested v2.1 subset below it."""
    root = Path(dataset_root).expanduser().resolve()
    if (root / "meta" / "info.json").is_file():
        return [root]
    return sorted({path.parent.parent for path in root.glob("**/meta/info.json")})


def _stack_vector_column(frame: pd.DataFrame, column: str, source: Path) -> np.ndarray:
    if column not in frame.columns:
        raise KeyError(f"Missing {column!r} in {source}; available={list(frame.columns)}")
    values = [np.asarray(value, dtype=np.float64).reshape(-1) for value in frame[column].tolist()]
    if not values:
        raise ValueError(f"Empty {column!r} in {source}")
    try:
        return np.stack(values, axis=0)
    except ValueError as exc:
        raise ValueError(f"Ragged {column!r} vectors in {source}") from exc


def _payload(values: Iterable[np.ndarray]) -> dict[str, Any]:
    chunks = list(values)
    if not chunks:
        raise ValueError("Cannot calculate normalization statistics from zero samples.")
    data = np.concatenate(chunks, axis=0)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError(f"Expected nonempty [N,D] values, got {data.shape}")
    return {
        "min": data.min(axis=0).astype(np.float32).tolist(),
        "max": data.max(axis=0).astype(np.float32).tolist(),
        "mean": data.mean(axis=0).astype(np.float32).tolist(),
        "std": data.std(axis=0).astype(np.float32).tolist(),
        "q01": np.quantile(data, 0.01, axis=0).astype(np.float32).tolist(),
        "q99": np.quantile(data, 0.99, axis=0).astype(np.float32).tolist(),
        "count": [int(data.shape[0])],
    }


def compute_lerobot_v21_norm_stats(dataset_root: str | Path) -> dict[str, Any]:
    """Compute exact q01/q99, population std, and min/max across all subsets."""
    root = Path(dataset_root).expanduser().resolve()
    subsets = discover_lerobot_v21_subsets(root)
    if not subsets:
        raise FileNotFoundError(f"No LeRobot v2.1 dataset/subset found under {root}")

    samples: dict[str, list[np.ndarray]] = {key: [] for key in FEATURE_COLUMNS}
    parquet_count = 0
    for subset in subsets:
        parquet_files = sorted((subset / "data").glob("**/*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet data files found in subset {subset}")
        for parquet_path in parquet_files:
            frame = pd.read_parquet(parquet_path, columns=list(FEATURE_COLUMNS))
            for column in FEATURE_COLUMNS:
                samples[column].append(_stack_vector_column(frame, column, parquet_path))
            parquet_count += 1

    return {
        "schema_version": 1,
        "normalization": {"quantiles": [0.01, 0.99], "std": "population"},
        "subsets": [str(path.relative_to(root)) if path != root else "." for path in subsets],
        "parquet_files": parquet_count,
        **{column: _payload(values) for column, values in samples.items()},
    }


def write_lerobot_v21_norm_stats(dataset_root: str | Path, *, force: bool = False) -> Path:
    root = Path(dataset_root).expanduser().resolve()
    output = root / DEFAULT_STATS_FILENAME
    if output.exists() and not force and _contains_all_norm_stats(output):
        return output
    payload = compute_lerobot_v21_norm_stats(root)
    # Keep specialized action-space entries (for example relative-qpos
    # RobotWin statistics) written by other tools.
    if output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            existing.update(payload)
            payload = existing
    root.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write("\n")
        os.replace(temporary, output)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return output


def _contains_all_norm_stats(output: Path) -> bool:
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    required = {"min", "max", "mean", "std", "q01", "q99", "count"}
    return isinstance(payload, dict) and all(
        isinstance(payload.get(feature), dict) and required.issubset(payload[feature])
        for feature in FEATURE_COLUMNS
    )


def ensure_lerobot_v21_norm_stats(dataset_root: str | Path) -> Path:
    """Return root stats, calculating them once if they are absent.

    Dataset construction is parallel in the training launcher, so use an
    advisory lock to keep workers from all scanning the same parquet files.
    """
    root = Path(dataset_root).expanduser().resolve()
    output = root / DEFAULT_STATS_FILENAME
    if _contains_all_norm_stats(output):
        return output

    import fcntl

    lock_path = root / f".{DEFAULT_STATS_FILENAME}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            return output if _contains_all_norm_stats(output) else write_lerobot_v21_norm_stats(root, force=True)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
