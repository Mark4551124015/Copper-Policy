from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .lerobot_norm_stats import ensure_lerobot_v21_norm_stats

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

ROBOTWIN_QPOS_ACTION_MODE_ALIASES = {
    "abs": "abs_qpos",
    "absolute": "abs_qpos",
    "absolute_qpos": "abs_qpos",
    "abs_qpos": "abs_qpos",
    "qpos": "abs_qpos",
    "joint": "abs_qpos",
    "rel": "rel_qpos",
    "relative": "rel_qpos",
    "relative_qpos": "rel_qpos",
    "rel_qpos": "rel_qpos",
    "delta": "rel_qpos",
    "delta_qpos": "rel_qpos",
}

ACTION_SPACE_STATS_CONTAINERS = (
    "action_spaces",
    "action_space_stats",
)


def normalize_dataset_variant(value: Any) -> str:
    key = str(value or "mix").strip().lower()
    if key not in DATASET_VARIANT_ALIASES:
        raise ValueError(
            f"Unsupported dataset_variant={value!r}. "
            f"Expected one of {sorted(DATASET_VARIANT_ALIASES)}"
        )
    return DATASET_VARIANT_ALIASES[key]


def normalize_robotwin_qpos_action_mode(value: Any) -> str:
    key = str(value or "abs_qpos").strip().lower().replace("-", "_")
    if key not in ROBOTWIN_QPOS_ACTION_MODE_ALIASES:
        raise ValueError(
            f"Unsupported robotwin_qpos_action_mode={value!r}. "
            f"Expected one of {sorted(ROBOTWIN_QPOS_ACTION_MODE_ALIASES)}"
        )
    return ROBOTWIN_QPOS_ACTION_MODE_ALIASES[key]


def _stats_leaf_has_norm_params(value: Any) -> bool:
    return isinstance(value, Mapping) and (
        ("mean" in value and "std" in value)
        or ("min" in value and "max" in value)
        or ("q01" in value and "q99" in value)
    )


def _action_space_key_candidates(mode: str, action_horizon: int | None = None) -> tuple[str, ...]:
    keys = [mode]
    if action_horizon is not None:
        horizon = int(action_horizon)
        keys.extend(
            [
                f"{mode}_h{horizon}",
                f"{mode}_horizon{horizon}",
                f"{mode}_{horizon}",
            ]
        )
    return tuple(dict.fromkeys(keys))


def validate_action_space_stats_horizon(
    stats: Mapping[str, Any],
    *,
    mode: str,
    action_horizon: int | None,
) -> None:
    if action_horizon is None:
        return
    expected = int(action_horizon)
    for key in ("horizon", "action_horizon"):
        if key not in stats:
            continue
        actual = int(np.asarray(stats[key]).reshape(-1)[0])
        if actual != expected:
            raise ValueError(
                f"RobotWin {mode} action stats were computed for horizon={actual}, "
                f"but config action_horizon={expected}."
            )


def select_action_space_stats(
    stats: Mapping[str, Any],
    *,
    qpos_action_mode: Any,
    action_horizon: int | None,
    allow_top_level: bool = True,
) -> Mapping[str, Any]:
    mode = normalize_robotwin_qpos_action_mode(qpos_action_mode)

    for container_key in ACTION_SPACE_STATS_CONTAINERS:
        container = stats.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for action_key in _action_space_key_candidates(mode, action_horizon):
            value = container.get(action_key)
            if _stats_leaf_has_norm_params(value):
                validate_action_space_stats_horizon(value, mode=mode, action_horizon=action_horizon)
                return value

    for action_key in _action_space_key_candidates(mode, action_horizon):
        value = stats.get(action_key)
        if _stats_leaf_has_norm_params(value):
            validate_action_space_stats_horizon(value, mode=mode, action_horizon=action_horizon)
            return value

    if allow_top_level and _stats_leaf_has_norm_params(stats):
        validate_action_space_stats_horizon(stats, mode=mode, action_horizon=action_horizon)
        return stats

    raise KeyError(
        f"Could not find RobotWin action stats for mode={mode!r}, horizon={action_horizon!r}. "
        f"Available top-level keys: {sorted(stats.keys())}"
    )


def _normalize_repo_allowlist(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    raw_items = [value] if isinstance(value, str) else list(value)
    items: list[str] = []
    for item in raw_items:
        for token in str(item).split(","):
            cleaned = token.strip()
            if cleaned:
                items.append(cleaned)
    return tuple(sorted(set(items)))


def _lookup_feature_stats(stats: Mapping[str, Any], feature_key: str) -> Mapping[str, Any]:
    if "." in feature_key:
        cur: Any = stats
        for part in feature_key.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if isinstance(cur, Mapping):
            return cur

    if feature_key in stats and isinstance(stats[feature_key], Mapping):
        return stats[feature_key]

    fallback_paths = (
        ("state", "default"),
        ("observation", "state"),
    )
    for path in fallback_paths:
        cur: Any = stats
        for part in path:
            if not isinstance(cur, Mapping) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if isinstance(cur, Mapping):
            return cur

    raise KeyError(
        f"Could not find stats for {feature_key!r}. "
        f"Top-level keys: {sorted(stats.keys())}"
    )


def _lookup_global_action_space_stats(
    dataset_root: Path,
    *,
    qpos_action_mode: Any,
    action_horizon: int | None,
) -> Mapping[str, Any]:
    global_stats_path = dataset_root / "global_stats.json"
    if not global_stats_path.exists():
        raise FileNotFoundError(f"RobotWin global stats not found: {global_stats_path}")
    payload = json.loads(global_stats_path.read_text())
    return select_action_space_stats(
        payload,
        qpos_action_mode=qpos_action_mode,
        action_horizon=action_horizon,
        allow_top_level=False,
    )


def _repo_filter_candidates(task_dir: Path, subset_dir: Path) -> set[str]:
    task_name = task_dir.name
    subset_name = subset_dir.name
    lowered = subset_name.lower()
    candidates = {
        task_name,
        subset_name,
        f"{task_name}/{subset_name}",
    }
    if "clean" in lowered:
        candidates.add("clean")
    if "randomized" in lowered or "random" in lowered:
        candidates.add("randomized")
        candidates.add("random")
    return candidates


def _subset_matches_variant(subset_dir: Path, variant: str) -> bool:
    normalized = normalize_dataset_variant(variant)
    if normalized == "mix":
        return True
    candidates = _repo_filter_candidates(subset_dir.parent, subset_dir)
    return normalized in candidates


def _subset_matches_allowlist(subset_dir: Path, allowlist: tuple[str, ...]) -> bool:
    if not allowlist:
        return True
    candidates = _repo_filter_candidates(subset_dir.parent, subset_dir)
    return bool(set(allowlist).intersection(candidates))


def _resolve_dataset_root(dataset_path: str | Path) -> Path:
    return Path(dataset_path).expanduser().resolve()


def _extract_count(value: Any) -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Invalid empty count in RobotWin stats.")
    return float(arr[0])


def _aggregate_feature_stats(records: list[Mapping[str, Any]]) -> dict[str, list[float]]:
    if not records:
        raise ValueError("Cannot aggregate empty RobotWin stats record list.")

    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    counts: list[float] = []
    for record in records:
        means.append(np.asarray(record["mean"], dtype=np.float64))
        stds.append(np.asarray(record["std"], dtype=np.float64))
        mins.append(np.asarray(record["min"], dtype=np.float64))
        maxs.append(np.asarray(record["max"], dtype=np.float64))
        counts.append(_extract_count(record["count"]))

    total_count = float(np.sum(counts))
    if total_count <= 0:
        raise ValueError("RobotWin stats have non-positive total count.")

    weighted_mean = np.sum(
        [mean * count for mean, count in zip(means, counts)],
        axis=0,
    ) / total_count
    second_moment = np.sum(
        [(std ** 2 + mean ** 2) * count for mean, std, count in zip(means, stds, counts)],
        axis=0,
    ) / total_count
    variance = np.maximum(second_moment - weighted_mean ** 2, 0.0)
    aggregated = {
        "min": np.min(np.stack(mins, axis=0), axis=0).astype(np.float32).tolist(),
        "max": np.max(np.stack(maxs, axis=0), axis=0).astype(np.float32).tolist(),
        "mean": weighted_mean.astype(np.float32).tolist(),
        "std": np.sqrt(variance).astype(np.float32).tolist(),
        "count": [int(round(total_count))],
    }
    return aggregated


def _iter_subset_feature_stats(subset_dir: Path, feature_key: str) -> list[Mapping[str, Any]]:
    stats_path = subset_dir / "meta" / "stats.json"
    if stats_path.is_file():
        payload = json.loads(stats_path.read_text())
        return [_lookup_feature_stats(payload, feature_key)]

    episodes_stats_path = subset_dir / "meta" / "episodes_stats.jsonl"
    if episodes_stats_path.is_file():
        records: list[Mapping[str, Any]] = []
        with episodes_stats_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                stats_payload = payload.get("stats")
                if not isinstance(stats_payload, Mapping):
                    raise KeyError(
                        f"Invalid RobotWin episodes_stats record in {episodes_stats_path}: missing 'stats' mapping"
                    )
                records.append(_lookup_feature_stats(stats_payload, feature_key))
        if not records:
            raise ValueError(f"No per-episode stats found in {episodes_stats_path}")
        return records

    return []


def _iter_lerobot_subset_dirs(dataset_root: Path) -> list[Path]:
    """Discover LeRobot subsets in either supported on-disk layout."""
    if (dataset_root / "meta" / "info.json").is_file():
        return [dataset_root]

    subset_dirs: list[Path] = []
    for child in sorted(dataset_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "meta" / "info.json").is_file():
            subset_dirs.append(child)
            continue
        for grandchild in sorted(child.iterdir()):
            if grandchild.is_dir() and (grandchild / "meta" / "info.json").is_file():
                subset_dirs.append(grandchild)
    return subset_dirs


@lru_cache(maxsize=64)
def _resolve_robotwin_feature_stats_cached(
    dataset_root_str: str,
    feature_key: str,
    dataset_variant: str,
    repo_allowlist: tuple[str, ...],
) -> dict[str, list[float]]:
    dataset_root = Path(dataset_root_str)
    global_stats_path = dataset_root / "global_stats.json"
    if global_stats_path.exists():
        payload = json.loads(global_stats_path.read_text())
        try:
            return dict(_lookup_feature_stats(payload, feature_key))
        except KeyError:
            pass

    records: list[Mapping[str, Any]] = []
    for subset_dir in _iter_lerobot_subset_dirs(dataset_root):
        if not _subset_matches_variant(subset_dir, dataset_variant):
            continue
        if not _subset_matches_allowlist(subset_dir, repo_allowlist):
            continue
        records.extend(_iter_subset_feature_stats(subset_dir, feature_key))

    if not records:
        raise FileNotFoundError(
            "Could not find any RobotWin stats payloads matching the requested filters: "
            f"root={dataset_root} dataset_variant={dataset_variant!r} allowlist={list(repo_allowlist)!r}"
        )

    return _aggregate_feature_stats(records)


def resolve_robotwin_feature_stats(
    dataset_path: str | Path,
    feature_key: str,
    dataset_variant: Any = "mix",
    dataset_repo_allowlist: Any = None,
) -> dict[str, list[float]]:
    dataset_root = _resolve_dataset_root(dataset_path)
    # v2.1 metadata has no percentile fields.  Materialize a root-level file
    # lazily so q01/q99, z-score, and min/max share one reproducible source.
    ensure_lerobot_v21_norm_stats(dataset_root)
    normalized_variant = normalize_dataset_variant(dataset_variant)
    allowlist = _normalize_repo_allowlist(dataset_repo_allowlist)
    return _resolve_robotwin_feature_stats_cached(
        str(dataset_root),
        str(feature_key),
        normalized_variant,
        allowlist,
    )


def resolve_robotwin_action_space_stats(
    dataset_path: str | Path,
    *,
    qpos_action_mode: Any,
    action_horizon: int | None,
    dataset_variant: Any = "mix",
    dataset_repo_allowlist: Any = None,
) -> dict[str, list[float]]:
    dataset_root = _resolve_dataset_root(dataset_path)
    ensure_lerobot_v21_norm_stats(dataset_root)
    mode = normalize_robotwin_qpos_action_mode(qpos_action_mode)
    if mode == "abs_qpos":
        global_stats_path = dataset_root / "global_stats.json"
        if global_stats_path.exists():
            payload = json.loads(global_stats_path.read_text())
            try:
                return dict(
                    select_action_space_stats(
                        payload,
                        qpos_action_mode=mode,
                        action_horizon=action_horizon,
                        allow_top_level=False,
                    )
                )
            except KeyError:
                return dict(_lookup_feature_stats(payload, "action"))
        return resolve_robotwin_feature_stats(
            dataset_path=dataset_path,
            feature_key="action",
            dataset_variant=dataset_variant,
            dataset_repo_allowlist=dataset_repo_allowlist,
        )

    return dict(
        _lookup_global_action_space_stats(
            dataset_root,
            qpos_action_mode=mode,
            action_horizon=action_horizon,
        )
    )
