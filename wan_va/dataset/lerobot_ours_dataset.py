from __future__ import annotations

import hashlib
import html
import json
import os
import re
import subprocess
import io
from collections import OrderedDict
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterator, List, Mapping, Optional, Sequence

import lmdb
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Sampler

from lerobot.constants import HF_LEROBOT_HOME
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import get_episode_data_index
import packaging
from .robotwin_stats import (
    normalize_robotwin_qpos_action_mode,
    resolve_robotwin_action_space_stats,
    resolve_robotwin_feature_stats,
    select_action_space_stats,
)

ROBOTWIN_CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
TEXT_EMB_INDEX_FILENAME = "index.json"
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


def _prompt_clean(text: str) -> str:
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def _text_to_slug(text: str) -> str:
    """Deterministic filename slug for a task text. Must match preprocess_text_emb.py."""
    text = _prompt_clean(text)
    if not text:
        return "empty"
    text = text.replace(" ", "_")
    text = re.sub(r"[^\w\-]", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "empty"


def _text_to_hash(text: str) -> str:
    text = _prompt_clean(text)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _apply_instruction_template(task_text: str, instruction_template: str | None) -> str:
    text = _prompt_clean(task_text or "")
    if not instruction_template:
        return text
    return instruction_template.format(task=text)


def _load_text_emb_index(path: Path) -> Optional[dict[str, dict[str, str]]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"Invalid text embedding index format: {path}")

    prompt_to_file: dict[str, str] = {}
    raw_to_file: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        filename = str(entry.get("file") or "").strip()
        if not filename:
            continue
        prompt_text = _prompt_clean(str(entry.get("prompt_text") or ""))
        raw_text = _prompt_clean(str(entry.get("raw_text") or ""))
        if prompt_text not in prompt_to_file:
            prompt_to_file[prompt_text] = filename
        if raw_text not in raw_to_file:
            raw_to_file[raw_text] = filename

    return {
        "prompt_to_file": prompt_to_file,
        "raw_to_file": raw_to_file,
    }


def _cfg_get(cfg: Any, key: str) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, None)
    return getattr(cfg, key, None)


def _cfg_require(cfg: Any, key: str) -> Any:
    value = _cfg_get(cfg, key)
    if value is None:
        raise KeyError(f"Missing required config key: {key}")
    return value


def _build_ratio_teacher_offsets(
    action_horizon: int,
    action_frame_ratio: float,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")
    if action_frame_ratio <= 0:
        raise ValueError(f"action_frame_ratio must be positive, got {action_frame_ratio}")

    sampled_offsets = [0]
    step_idx = 1
    while True:
        offset = int(round(float(step_idx) * float(action_frame_ratio)))
        if offset > int(action_horizon):
            break
        if offset <= sampled_offsets[-1]:
            offset = sampled_offsets[-1] + 1
            if offset > int(action_horizon):
                break
        sampled_offsets.append(offset)
        step_idx += 1

    # Use non-overlapping 2-frame V-JEPA pairs over the downsampled timeline:
    # [0, 4, 8, 12, 16, ...] -> current=0, future pairs=(4,8),(12,16),...
    # Cache lookup uses pair head offsets [4, 12, 20, ...] while semantic time
    # placement stays on pair tails [8, 16, 24, ...].
    head_offsets = sampled_offsets[1:-1:2]
    tail_offsets = sampled_offsets[2::2]

    if not head_offsets or not tail_offsets or len(head_offsets) != len(tail_offsets):
        raise ValueError(
            "action_frame_ratio produced no valid future teacher pairs: "
            f"action_horizon={action_horizon}, action_frame_ratio={action_frame_ratio}, sampled_offsets={sampled_offsets}"
        )
    return tuple(head_offsets), tuple(tail_offsets)


def _normalize_per_view_image_sizes(cfg: Any, num_views: int) -> tuple[tuple[int, int], ...]:
    raw_sizes = _cfg_get(cfg, "per_view_image_sizes")
    if raw_sizes is None:
        image_h, image_w = tuple(_cfg_require(cfg, "per_view_image_size"))
        return tuple((int(image_h), int(image_w)) for _ in range(num_views))
    view_sizes = tuple((int(h), int(w)) for h, w in raw_sizes)
    if len(view_sizes) != int(num_views):
        raise ValueError(
            "per_view_image_sizes must provide one (H,W) pair per view, "
            f"got {len(view_sizes)} for num_views={num_views}"
        )
    return view_sizes


def resolve_repo_id_and_root(repo_id: str) -> tuple[str, Path]:
    repo_path = Path(repo_id).expanduser()
    hf_home = HF_LEROBOT_HOME.expanduser().resolve()
    if repo_path.exists():
        root = repo_path.resolve()
        try:
            normalized_repo_id = root.relative_to(hf_home).as_posix()
        except ValueError:
            normalized_repo_id = root.as_posix()
        return normalized_repo_id, root
    root = (HF_LEROBOT_HOME / repo_id).expanduser().resolve()
    return repo_id, root


def recursive_find_file(directory: str | os.PathLike[str], filename: str = "info.json") -> list[str]:
    result: list[str] = []
    for root, _dirs, files in os.walk(directory):
        if filename in files:
            result.append(os.path.join(root, filename))
    return result


def _normalize_dataset_repo_filters(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        raw_items = value.split(",")
    else:
        raw_items = list(value)
    filters: list[str] = []
    for item in raw_items:
        token = str(item).strip()
        if token:
            filters.append(token)
    return tuple(filters)


def _normalize_dataset_variant(value: Any) -> str:
    key = str(value or "mix").strip().lower()
    if key not in DATASET_VARIANT_ALIASES:
        raise ValueError(
            f"Unsupported dataset_variant={value!r}. "
            f"Expected one of {sorted(DATASET_VARIANT_ALIASES)}"
        )
    return DATASET_VARIANT_ALIASES[key]


def _normalize_task_filters(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    filters: list[str] = []
    raw_items = [value] if isinstance(value, str) else list(value)
    for item in raw_items:
        for token in str(item).split(","):
            cleaned = _prompt_clean(token)
            if cleaned:
                filters.append(cleaned)
    return tuple(filters)


def _robotwin_task_filter_uses_repo_names(config: Any) -> bool:
    env_type = str(_cfg_get(config, "env_type") or "").strip().lower()
    return env_type == "robotwin_tshape"


def _repo_display_name(repo_path: str, config: Any) -> str:
    path = Path(repo_path)
    if _robotwin_task_filter_uses_repo_names(config):
        return path.parent.name or path.name
    return path.name


def _task_filter_candidates(tasks: Any) -> tuple[str, ...]:
    if isinstance(tasks, str):
        raw_items = [tasks]
    elif isinstance(tasks, Sequence):
        raw_items = list(tasks)
    else:
        raw_items = []

    candidates: set[str] = set()
    for item in raw_items:
        cleaned = _prompt_clean(str(item))
        if not cleaned:
            continue
        candidates.add(cleaned)
        candidates.add(_text_to_slug(cleaned))
    return tuple(sorted(candidates))


def _repo_filter_candidates(repo_path: str) -> tuple[str, ...]:
    path = Path(repo_path)
    base = path.name
    parent = path.parent.name
    candidates = {base, parent, f"{parent}/{base}"}
    suffix = "_no_noops_lerobot"
    if base.endswith(suffix):
        candidates.add(base[: -len(suffix)])
    lowered = base.lower()
    if "clean" in lowered:
        candidates.add("clean")
    if "randomized" in lowered or "random" in lowered:
        candidates.add("randomized")
        candidates.add("random")
    return tuple(sorted(candidates))


def _repo_matches_variant(repo_path: str, variant: str) -> bool:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return True
    candidates = set(_repo_filter_candidates(repo_path))
    return normalized in candidates


def _filter_repo_list_by_variant(repo_list: list[str], variant: Any) -> list[str]:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return repo_list
    selected = [repo for repo in repo_list if _repo_matches_variant(repo, normalized)]
    if not selected:
        raise ValueError(
            f"dataset_variant={normalized!r} matched no datasets under discovered repo list."
        )
    return selected


def _filter_repo_list(repo_list: list[str], allowlist: Any) -> list[str]:
    filters = _normalize_dataset_repo_filters(allowlist)
    if not filters:
        return repo_list
    filter_set = set(filters)
    selected = [repo for repo in repo_list if filter_set.intersection(_repo_filter_candidates(repo))]
    if not selected:
        available = sorted({candidate for repo in repo_list for candidate in _repo_filter_candidates(repo)})
        raise ValueError(
            "dataset_repo_allowlist matched no datasets. "
            f"Requested={sorted(filter_set)} available={available}"
        )
    return selected


def _filter_episode_indices_by_task(
    episodes_meta: Mapping[Any, Any],
    allowlist: Any,
) -> list[int] | None:
    filters = _normalize_task_filters(allowlist)
    if not filters:
        return None

    filter_set = set(filters)
    selected: list[int] = []
    available: set[str] = set()
    for _episode_key, value in episodes_meta.items():
        tasks = value.get("tasks", []) if isinstance(value, Mapping) else []
        candidates = _task_filter_candidates(tasks)
        available.update(candidates)
        if filter_set.intersection(candidates):
            selected.append(int(value["episode_index"]))

    if not selected:
        raise ValueError(
            "task_allowlist matched no episodes. "
            f"Requested={sorted(filter_set)} available={sorted(available)}"
        )
    return selected


def _split_episode_indices(
    episode_indices: Sequence[int] | None,
    *,
    total_episodes: int,
    val_set_proportion: float,
    is_training_set: bool,
    seed: int,
) -> list[int] | None:
    if val_set_proportion < 1e-6:
        return None if episode_indices is None else [int(v) for v in episode_indices]

    episode_pool = (
        list(range(int(total_episodes)))
        if episode_indices is None
        else [int(v) for v in episode_indices]
    )
    if not episode_pool:
        return []

    rng = np.random.default_rng(int(seed))
    shuffled = list(episode_pool)
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1.0 - float(val_set_proportion)))
    if is_training_set:
        return shuffled[:split_idx]
    return shuffled[split_idx:]


def get_relative_pose(pose: np.ndarray | torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(pose):
        pose = pose.detach().cpu().numpy()
    rot = R.from_quat(pose[:, 3:7])
    first_rot = R.from_quat(np.tile(pose[:1, 3:7], (pose.shape[0], 1)))
    trans = pose[:, :3]
    relative_trans = trans - trans[0:1]
    relative_rot = first_rot.inv() * rot
    relative_quat = relative_rot.as_quat()
    relative_pose = np.concatenate([relative_trans, relative_quat], axis=1)
    return torch.from_numpy(relative_pose)


def _to_float_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().clone().to(dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32)


def _lookup_stats_field(field_stats: Mapping[str, Any], name: str) -> torch.Tensor:
    if name in field_stats:
        return _to_float_tensor(field_stats[name])
    prefixed = f"global_{name}"
    if prefixed in field_stats:
        return _to_float_tensor(field_stats[prefixed])
    raise KeyError(
        f"Missing proprio stats field '{name}' or '{prefixed}'. "
        f"Available fields: {sorted(field_stats.keys())}"
    )


def _lookup_action_norm_stats(norm_stat: Mapping[str, Any], mode: str | None = None) -> tuple[str, np.ndarray, np.ndarray]:
    requested = (mode or "").strip().lower()
    if requested in {"", "auto"}:
        if "mean" in norm_stat and "std" in norm_stat:
            requested = "z-score"
        elif "min" in norm_stat and "max" in norm_stat:
            requested = "min/max"
        elif "q01" in norm_stat and "q99" in norm_stat:
            requested = "q01/q99"
        else:
            requested = "unknown"

    if requested == "z-score":
        lower_key, upper_key = "mean", "std"
    elif requested == "min/max":
        lower_key, upper_key = "min", "max"
    elif requested == "q01/q99":
        lower_key, upper_key = "q01", "q99"
    else:
        raise KeyError(
            "norm_stat must contain either mean/std, min/max, or q01/q99. "
            f"Available keys: {sorted(norm_stat.keys())}"
        )

    if lower_key not in norm_stat or upper_key not in norm_stat:
        raise KeyError(
            f"norm_stat for mode {requested!r} must contain {lower_key}/{upper_key}. "
            f"Available keys: {sorted(norm_stat.keys())}"
        )

    return (
        requested,
        np.array(norm_stat[lower_key], dtype=float)[None],
        np.array(norm_stat[upper_key], dtype=float)[None],
    )


def _build_exclude_mask(dim: int, exclude_dims: Sequence[int] | None) -> np.ndarray:
    mask = np.zeros(dim, dtype=bool)
    if exclude_dims is None:
        return mask
    for idx in exclude_dims:
        idx_int = int(idx)
        if idx_int < 0 or idx_int >= dim:
            raise ValueError(f"Exclude dim index out of range: dim={dim}, idx={idx_int}")
        mask[idx_int] = True
    return mask


def _build_action_affine_params(mode: str, center: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mode == "z-score":
        affine_scale = 1.0 / (scale + 1e-8)
        affine_offset = -center / (scale + 1e-8)
        return affine_scale, affine_offset

    input_min = center.copy()
    input_max = scale.copy()
    input_range = input_max - input_min
    ignore_dim = input_range < 1e-4
    safe_range = input_range.copy()
    safe_range[ignore_dim] = 2.0

    affine_scale = 2.0 / safe_range
    affine_offset = -1.0 - affine_scale * input_min
    affine_offset[ignore_dim] = -input_min[ignore_dim]
    return affine_scale, affine_offset


def _lookup_feature_stats(stats: Mapping[str, Any], feature_key: str) -> Mapping[str, Any]:
    if feature_key in stats and isinstance(stats[feature_key], Mapping):
        return stats[feature_key]

    # Be permissive across LeRobot/FastWAM-style stats layouts.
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
        f"Could not find proprio stats for '{feature_key}'. "
        f"Top-level stats keys: {sorted(stats.keys())}"
    )


def _load_global_feature_stats_from_root(config: Any, feature_key: str) -> Mapping[str, Any]:
    dataset_path = str(_cfg_require(config, "dataset_path"))
    return resolve_robotwin_feature_stats(
        dataset_path=dataset_path,
        feature_key=feature_key,
        dataset_variant=_cfg_get(config, "dataset_variant"),
        dataset_repo_allowlist=_cfg_get(config, "dataset_repo_allowlist"),
    )


def _is_robotwin_joint_action_config(config: Any) -> bool:
    env_type = str(_cfg_get(config, "env_type") or "").strip().lower()
    action_space = str(_cfg_get(config, "robotwin_action_space") or "").strip().lower()
    action_dim = int(_cfg_get(config, "action_dim") or 0)
    return env_type == "robotwin_tshape" and (action_space == "joint" or action_dim == 14)


def _resolve_action_norm_stats(config: Any, action_horizon: int | None = None) -> Mapping[str, Any]:
    norm_stat = dict(_cfg_require(config, "norm_stat"))
    action_norm_mode = _cfg_get(config, "action_norm_mode")
    if _is_robotwin_joint_action_config(config):
        qpos_action_mode = normalize_robotwin_qpos_action_mode(_cfg_get(config, "robotwin_qpos_action_mode"))
        if norm_stat:
            try:
                selected = select_action_space_stats(
                    norm_stat,
                    qpos_action_mode=qpos_action_mode,
                    action_horizon=action_horizon,
                    allow_top_level=True,
                )
                _lookup_action_norm_stats(selected, action_norm_mode)
                return selected
            except KeyError:
                pass

        global_action_stats = resolve_robotwin_action_space_stats(
            dataset_path=str(_cfg_require(config, "dataset_path")),
            qpos_action_mode=qpos_action_mode,
            action_horizon=action_horizon,
            dataset_variant=_cfg_get(config, "dataset_variant"),
            dataset_repo_allowlist=_cfg_get(config, "dataset_repo_allowlist"),
        )
        merged = dict(global_action_stats)
        merged.update(norm_stat)
        _lookup_action_norm_stats(merged, action_norm_mode)
        return merged

    try:
        _lookup_action_norm_stats(norm_stat, action_norm_mode)
        return norm_stat
    except KeyError:
        dataset_path = _cfg_get(config, "dataset_path")
        if not dataset_path:
            raise

    global_action_stats = _load_global_feature_stats_from_root(config, "action")
    merged = dict(global_action_stats)
    merged.update(norm_stat)
    _lookup_action_norm_stats(merged, action_norm_mode)
    return merged


class SemanticChunkLeRobotDataset(LeRobotDataset):
    def __init__(self, repo_id: str, config: Any):
        self.repo_id, self.root = resolve_repo_id_and_root(repo_id)
        self.image_transforms = None
        self.delta_timestamps = None
        self.episodes = None
        self.tolerance_s = 1e-4
        self.revision = "v2.1"
        self.video_backend = "pyav"
        self.delta_indices = None
        self.batch_encoding_size = 1
        self.episodes_since_last_encoding = 0
        self.image_writer = None
        self.episode_buffer = None
        self.root.mkdir(exist_ok=True, parents=True)

        self.meta = LeRobotDatasetMetadata(self.repo_id, self.root, self.revision, force_cache_sync=False)
        self.task_allowlist = _normalize_task_filters(_cfg_get(config, "task_allowlist"))
        if _robotwin_task_filter_uses_repo_names(config):
            filtered_episodes = None
        else:
            filtered_episodes = _filter_episode_indices_by_task(self.meta.episodes, self.task_allowlist)
        val_set_proportion = float(_cfg_get(config, "val_set_proportion") or 0.0)
        is_training_set_raw = _cfg_get(config, "is_training_set")
        is_training_set = True if is_training_set_raw is None else bool(is_training_set_raw)
        val_set_seed = int(_cfg_get(config, "val_set_seed") or _cfg_get(config, "seed") or 42)
        split_episodes = _split_episode_indices(
            filtered_episodes,
            total_episodes=self.meta.total_episodes,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            seed=val_set_seed,
        )
        if split_episodes is not None:
            self.episodes = split_episodes
        if self.episodes is not None and self.meta._version >= packaging.version.parse("v2.1"):
            episodes_stats = [self.meta.episodes_stats[ep_idx] for ep_idx in self.episodes]
            self.stats = aggregate_stats(episodes_stats)

        pixel_source = str(_cfg_get(config, "pixel_source") or "auto")
        episodes = self.episodes if self.episodes is not None else list(range(self.meta.total_episodes))
        required_paths = [self.root / self.meta.get_data_file_path(ep_idx) for ep_idx in episodes]
        if pixel_source != "dino_frames" and len(self.meta.video_keys) > 0:
            required_paths.extend(
                self.root / self.meta.get_video_file_path(ep_idx, vid_key)
                for vid_key in self.meta.video_keys
                for ep_idx in episodes
            )
        try:
            assert all(path.is_file() for path in required_paths)
            self.hf_dataset = self.load_hf_dataset()
        except (AssertionError, FileNotFoundError, NotADirectoryError):
            raise FileNotFoundError(
                f"Failed to load local LeRobot dataset from {self.root}. "
                "Check dataset_path and ensure meta/info.json and data files exist."
            )

        self.episode_data_index = get_episode_data_index(self.meta.episodes, self.episodes)
        self._episode_subset_pos = None
        if self.episodes is not None:
            self._episode_subset_pos = {int(ep_idx): pos for pos, ep_idx in enumerate(self.episodes)}
        self.config = config

        self.used_video_keys = list(_cfg_require(config, "obs_cam_keys"))
        self.num_views = len(self.used_video_keys)
        self.env_type = str(_cfg_require(config, "env_type"))
        self.action_dim = int(_cfg_require(config, "action_dim"))
        action_space_cfg = str(_cfg_get(config, "robotwin_action_space") or "").strip().lower()
        if not action_space_cfg:
            action_space_cfg = "eef" if self.action_dim == 16 else "joint"
        if action_space_cfg not in {"eef", "joint"}:
            raise ValueError(
                f"Unsupported robotwin_action_space={action_space_cfg!r}. "
                "Expected one of: eef, joint."
            )
        self.robotwin_action_space = action_space_cfg
        self.robotwin_qpos_action_mode = normalize_robotwin_qpos_action_mode(
            _cfg_get(config, "robotwin_qpos_action_mode")
        )
        self.auto_realign_absolute_actions = bool(
            _cfg_get(config, "auto_realign_absolute_actions") or False
        )
        self.absolute_action_realign_ratio = float(
            _cfg_get(config, "absolute_action_realign_ratio") or 0.95
        )
        self.absolute_action_realign_atol = float(
            _cfg_get(config, "absolute_action_realign_atol") or 1e-5
        )
        self.absolute_action_realign_rtol = float(
            _cfg_get(config, "absolute_action_realign_rtol") or 1e-5
        )
        if not 0.0 <= self.absolute_action_realign_ratio <= 1.0:
            raise ValueError(
                "absolute_action_realign_ratio must be in [0, 1], "
                f"got {self.absolute_action_realign_ratio}"
            )
        raw_abs_action_downsample_factor = _cfg_get(config, "abs_action_downsample_factor")
        self.abs_action_downsample_factor = (
            1.0 if raw_abs_action_downsample_factor is None else float(raw_abs_action_downsample_factor)
        )
        if self.abs_action_downsample_factor < 1.0 or not self.abs_action_downsample_factor.is_integer():
            raise ValueError(
                "abs_action_downsample_factor must be an integer >= 1.0, "
                f"got {self.abs_action_downsample_factor}"
            )
        self.abs_action_downsample_stride = int(self.abs_action_downsample_factor)

        self.action_per_frame = int(_cfg_require(config, "action_per_frame"))
        self.future_blocks = int(_cfg_require(config, "future_blocks"))
        self.action_horizon = self.future_blocks * self.action_per_frame
        self.chunk_stride = int(_cfg_require(config, "chunk_stride"))
        raw_action_frame_ratio = _cfg_get(config, "action_frame_ratio")
        self.action_frame_ratio = None if raw_action_frame_ratio is None else float(raw_action_frame_ratio)
        self.teacher_compression_frames = int(_cfg_require(config, "teacher_compression_frames"))
        self.teacher_compression_skip = int(_cfg_get(config, "teacher_compression_skip") or 1)
        self.full_horizon_teacher_coverage = bool(_cfg_get(config, "full_horizon_teacher_coverage") or False)
        self.future_pool_size = int(_cfg_get(config, "future_pool_size") or 1)
        self.require_last_teacher_tail = bool(_cfg_require(config, "require_last_teacher_tail"))
        self.min_teacher_steps = int(_cfg_require(config, "min_teacher_steps"))
        self.force_last_frame_supervise = bool(_cfg_get(config, "force_last_frame_supervise") or False)
        self.compact_latent_enabled = bool(_cfg_get(config, "compact_latent_enabled") or False)
        enable_future_loss_cfg = _cfg_get(config, "enable_future_loss")
        if enable_future_loss_cfg is None:
            self.enable_future_loss = bool(_cfg_get(config, "enable_compact_future") is not False)
        else:
            self.enable_future_loss = bool(enable_future_loss_cfg)
        self.enable_compact_future = self.enable_future_loss
        self.defer_future_pool_to_model = self.compact_latent_enabled and self.enable_future_loss

        self.pixel_source = str(_cfg_require(config, "pixel_source"))
        self.mp4_decoder = str(_cfg_require(config, "mp4_decoder"))
        self.pixel_normalize_to_neg1_pos1 = bool(_cfg_require(config, "pixel_normalize_to_neg1_pos1"))
        self.online_vjepa = bool(_cfg_get(config, "online_vjepa"))
        self.online_vjepa_single_frame = bool(_cfg_get(config, "online_vjepa_single_frame"))
        self.pixel_transfer_uint8 = bool(_cfg_get(config, "pixel_transfer_uint8") or False)
        if self.pixel_transfer_uint8 and not self.pixel_normalize_to_neg1_pos1:
            raise ValueError("pixel_transfer_uint8 requires pixel_normalize_to_neg1_pos1")
        self.per_view_image_sizes = _normalize_per_view_image_sizes(config, self.num_views)
        self.per_view_image_size = tuple(self.per_view_image_sizes[0])
        self.video_layout = str(_cfg_get(config, "video_layout") or "per_view")
        self.robotwin_current_view_resize_mode = str(
            _cfg_get(config, "robotwin_current_view_resize_mode") or "center_crop"
        ).strip().lower()
        if self.robotwin_current_view_resize_mode not in {"center_crop", "direct"}:
            raise ValueError(
                "robotwin_current_view_resize_mode must be 'center_crop' or 'direct', "
                f"got {self.robotwin_current_view_resize_mode!r}"
            )
        self.robotwin_source_video_keys = tuple(_cfg_get(config, "robotwin_source_video_keys") or ROBOTWIN_CAMERA_KEYS)
        if self.video_layout == "robotwin" and len(self.used_video_keys) != 1:
            raise ValueError(
                "video_layout='robotwin' expects exactly one cache key in obs_cam_keys, "
                f"got {self.used_video_keys}"
            )
        self.frame_lmdb_env_cache_size = int(_cfg_get(config, "frame_lmdb_env_cache_size") or 32)
        self._frame_lmdb_envs: OrderedDict[str, lmdb.Environment] = OrderedDict()
        self.teacher_payload_cache_size = int(_cfg_get(config, "teacher_payload_cache_size") or 8)
        self._teacher_payload_cache: OrderedDict[int, dict[str, dict[str, Any]]] = OrderedDict()
        self.use_runtime_current_vjepa_anchor = bool(_cfg_get(config, "use_runtime_current_vjepa_anchor") or False)
        self.use_runtime_future_vjepa_teacher = bool(_cfg_get(config, "use_runtime_future_vjepa_teacher") or False)

        self.return_latents = bool(_cfg_require(config, "return_latents"))
        self.return_text_emb = bool(_cfg_require(config, "return_text_emb"))
        self.allow_missing_latents = bool(_cfg_require(config, "allow_missing_latents"))
        self.cfg_prob = float(_cfg_require(config, "cfg_prob"))
        self.instruction_template = _cfg_get(config, "instruction_template")
        use_proprio_cfg = _cfg_get(config, "use_proprio")
        self.use_proprio = True if use_proprio_cfg is None else bool(use_proprio_cfg)
        text_emb_max_tokens = _cfg_get(config, "text_emb_max_tokens")
        self.text_emb_max_tokens = 64 if text_emb_max_tokens is None else int(text_emb_max_tokens)
        if self.text_emb_max_tokens == 0 or self.text_emb_max_tokens < -1:
            raise ValueError(
                f"text_emb_max_tokens must be -1 or a positive integer, got {self.text_emb_max_tokens}"
            )

        self.latent_subdir = str(_cfg_require(config, "latent_subdir"))
        self.text_emb_subdir = str(_cfg_require(config, "text_emb_subdir"))
        self.dino_subdir = str(_cfg_require(config, "dino_subdir"))
        self.vjepa_subdir = str(_cfg_get(config, "vjepa_subdir") or "latents/VJEPA")
        self.lmdb_subdir = str(_cfg_get(config, "lmdb_subdir") or "lmdb")
        self.latent_path = self.root / self.latent_subdir
        self.text_emb_path = self.root / self.text_emb_subdir
        self.text_emb_index = _load_text_emb_index(self.text_emb_path / TEXT_EMB_INDEX_FILENAME)
        self.dino_path = self.root / self.dino_subdir
        self.vjepa_path = self.root / self.vjepa_subdir
        self.teacher_type = str(_cfg_get(config, "teacher_type") or "dino").lower()
        self.lmdb_path = self.root / self.lmdb_subdir

        empty_emb_path = _cfg_require(config, "empty_emb_path")
        self.empty_emb = torch.load(empty_emb_path, weights_only=False)

        norm_stat = _resolve_action_norm_stats(config, action_horizon=self.action_horizon)
        self.action_norm_mode, self.action_norm_center, self.action_norm_scale = _lookup_action_norm_stats(
            norm_stat,
            _cfg_get(config, "action_norm_mode"),
        )
        self.action_norm_affine_scale, self.action_norm_affine_offset = _build_action_affine_params(
            self.action_norm_mode,
            self.action_norm_center,
            self.action_norm_scale,
        )
        self.action_zscore_exclude_mask = _build_exclude_mask(
            self.action_dim,
            _cfg_get(config, "action_zscore_exclude_dims"),
        )[None, :]
        delta_action_dim_mask = _cfg_get(config, "delta_action_dim_mask")
        if delta_action_dim_mask is None:
            delta_action_dim_mask = [True] * self.action_dim
        if (
            self.env_type == "robotwin_tshape"
            and self.robotwin_action_space == "joint"
            and self.robotwin_qpos_action_mode == "rel_qpos"
        ):
            delta_action_dim_mask = [True] * self.action_dim
        self.delta_action_dim_mask = np.asarray(delta_action_dim_mask, dtype=bool)
        if self.delta_action_dim_mask.shape != (self.action_dim,):
            raise ValueError(
                "delta_action_dim_mask must have one bool per action dim: "
                f"expected {(self.action_dim,)}, got {self.delta_action_dim_mask.shape}"
            )

        if self.future_blocks <= 0:
            raise ValueError("future_blocks must be positive")
        if self.chunk_stride <= 0:
            raise ValueError("chunk_stride must be positive")
        if self.teacher_compression_frames <= 0:
            raise ValueError("teacher_compression_frames must be positive")
        if self.future_pool_size <= 0:
            raise ValueError("future_pool_size must be positive")
        if self.action_per_frame <= 0:
            raise ValueError("action_per_frame must be positive")
        if self.action_frame_ratio is not None and self.action_frame_ratio <= 0:
            raise ValueError(f"action_frame_ratio must be positive, got {self.action_frame_ratio}")
        if self.action_per_frame % self.teacher_compression_frames != 0:
            raise ValueError(
                "action_per_frame must be divisible by teacher_compression_frames, "
                f"got {self.action_per_frame} and {self.teacher_compression_frames}"
            )

        # full_horizon_teacher_coverage=True: dense raw sampling then pool.
        #   stride = teacher_compression_frames // teacher_compression_skip
        #   samples_per_block = action_per_frame // stride
        #   num_teacher_samples = future_blocks * samples_per_block
        # full_horizon_teacher_coverage=False (legacy / DINO): one sample per block.
        #   stride = action_per_frame // teacher_compression_frames
        #   num_teacher_samples = future_blocks
        if self.action_frame_ratio is not None:
            if self.future_pool_size != 1:
                raise ValueError(
                    "action_frame_ratio mode expects future_pool_size=1 so sparse teacher steps are encoded directly, "
                    f"got future_pool_size={self.future_pool_size}"
                )
            teacher_offsets, teacher_target_offsets = _build_ratio_teacher_offsets(
                self.action_horizon,
                self.action_frame_ratio,
            )
            action_stride = self._action_temporal_stride()
            self.teacher_frame_offsets = tuple(offset * action_stride for offset in teacher_offsets)
            self.teacher_target_frame_offsets = tuple(offset * action_stride for offset in teacher_target_offsets)
            self.teacher_cache_stride = 0
            self.teacher_samples_per_action_block = 0
            self.num_teacher_samples = len(self.teacher_frame_offsets)
        else:
            if self.full_horizon_teacher_coverage:
                if self.teacher_compression_frames % self.teacher_compression_skip != 0:
                    raise ValueError(
                        "teacher_compression_frames must be divisible by teacher_compression_skip, "
                        f"got {self.teacher_compression_frames} and {self.teacher_compression_skip}"
                    )
                self.teacher_cache_stride = self.teacher_compression_frames // self.teacher_compression_skip
                if self.action_per_frame % self.teacher_cache_stride != 0:
                    raise ValueError(
                        "action_per_frame must be divisible by teacher_cache_stride, "
                        f"got {self.action_per_frame} and {self.teacher_cache_stride}"
                    )
                self.teacher_samples_per_action_block = self.action_per_frame // self.teacher_cache_stride
            else:
                self.teacher_cache_stride = self.action_per_frame // self.teacher_compression_frames
                self.teacher_samples_per_action_block = 1
            self.num_teacher_samples = self.future_blocks * self.teacher_samples_per_action_block
            native_teacher_frame_offsets = tuple(
                int(v) for v in (
                    torch.arange(1, self.num_teacher_samples + 1, dtype=torch.long) * int(self.teacher_cache_stride)
                ).tolist()
            )
            action_stride = self._action_temporal_stride()
            self.teacher_frame_offsets = tuple(offset * action_stride for offset in native_teacher_frame_offsets)
            self.teacher_target_frame_offsets = self.teacher_frame_offsets
            self.teacher_cache_stride *= action_stride

        if self.num_teacher_samples % self.future_pool_size != 0:
            raise ValueError(
                "num_teacher_samples must be divisible by future_pool_size, "
                f"got {self.num_teacher_samples} and {self.future_pool_size}"
            )
        self.teacher_stride_in_cache = self.teacher_cache_stride  # backward-compat alias
        self.semantic_future_blocks = self.num_teacher_samples // self.future_pool_size
        self._video_stream_cache: dict[str, tuple[int, int, float]] = {}
        self._absolute_action_realign_dataset = False
        self._absolute_action_realign_same_frame_ratio = 0.0

        self._hf_action_view = self.hf_dataset.with_format(type="torch", columns=["action"], output_all_columns=False)
        state_key = "observation.state"
        self._has_proprio = self.use_proprio and state_key in self.hf_dataset.column_names
        if self._has_proprio:
            self._hf_state_view = self.hf_dataset.with_format(type="torch", columns=[state_key], output_all_columns=False)
        elif self.use_proprio:
            raise ValueError(f"Dataset does not contain column '{state_key}'")
        if (
            self.env_type == "robotwin_tshape"
            and self.robotwin_action_space == "joint"
            and self.robotwin_qpos_action_mode == "rel_qpos"
            and not self._has_proprio
        ):
            raise ValueError("rel_qpos action mode requires use_proprio=True and dataset column 'observation.state'.")
        self.proprio_norm_mode = str(_cfg_get(config, "proprio_norm_mode") or "none").lower() if self.use_proprio else "none"
        self.proprio_norm_clip = float(_cfg_get(config, "proprio_norm_clip") or 5.0)
        self.proprio_zscore_exclude_dims = tuple(int(x) for x in (_cfg_get(config, "proprio_zscore_exclude_dims") or ()))
        self._proprio_norm = self._build_proprio_normalizer(state_key)
        self._initialize_absolute_action_realign()
        self.sample_index_mode = str(_cfg_get(config, "sample_index_mode") or "episode").lower()
        if self.sample_index_mode not in {"frame", "episode"}:
            raise ValueError(
                f"Unsupported sample_index_mode={self.sample_index_mode!r}. "
                "Use one of: frame, episode."
            )
        align_multiview_episode_length_cfg = _cfg_get(config, "align_multiview_episode_length")
        self.align_multiview_episode_length = (
            True if align_multiview_episode_length_cfg is None else bool(align_multiview_episode_length_cfg)
        )
        dataset_align_verbose_cfg = _cfg_get(config, "dataset_align_verbose")
        self.dataset_align_verbose = False if dataset_align_verbose_cfg is None else bool(dataset_align_verbose_cfg)
        self._episode_effective_length_cache: dict[int, int] = {}
        self._episode_trim_records: dict[int, dict[str, int]] = {}

        if self.sample_index_mode == "frame":
            self.samples = self._build_frame_anchor_samples()
        else:
            self.samples = self._build_fixed_chunk_samples()
        if self.dataset_align_verbose and self._episode_trim_records:
            preview = list(sorted(self._episode_trim_records.items()))[:10]
            print(
                f"[dataset-align] repo={self.repo_id} trimmed {len(self._episode_trim_records)} episodes "
                f"to the shortest multiview cache length"
            )
            for episode_index, detail in preview:
                print(f"[dataset-align] episode={episode_index} lengths={detail}")


    def _build_proprio_normalizer(self, state_key: str) -> dict[str, torch.Tensor | str] | None:
        if self.proprio_norm_mode in {"none", "false", "off", "disabled"}:
            return None
        if self.proprio_norm_mode not in {"z-score", "min/max", "q01/q99"}:
            raise ValueError(
                f"Unsupported proprio_norm_mode={self.proprio_norm_mode!r}. "
                "Only 'z-score', 'min/max', 'q01/q99', and 'none' are allowed for proprio normalization."
            )

        explicit = _cfg_get(self.config, "proprio_norm_stat")
        if explicit is not None:
            field_stats = _lookup_feature_stats(explicit, state_key)
        else:
            field_stats = _load_global_feature_stats_from_root(self.config, state_key)
        if self.proprio_norm_mode == "z-score":
            center = _lookup_stats_field(field_stats, "mean")
            scale = _lookup_stats_field(field_stats, "std")
        elif self.proprio_norm_mode == "q01/q99":
            center = _lookup_stats_field(field_stats, "q01")
            scale = _lookup_stats_field(field_stats, "q99")
        else:
            center = _lookup_stats_field(field_stats, "min")
            scale = _lookup_stats_field(field_stats, "max")
        return {"mode": self.proprio_norm_mode, "center": center.flatten(), "scale": scale.flatten()}

    def _normalize_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        if self._proprio_norm is None:
            return proprio
        mode = str(self._proprio_norm["mode"])
        center = self._proprio_norm["center"].to(device=proprio.device, dtype=proprio.dtype)
        scale = self._proprio_norm["scale"].to(device=proprio.device, dtype=proprio.dtype)
        if center.numel() != proprio.shape[-1] or scale.numel() != proprio.shape[-1]:
            raise ValueError(
                "proprio stats dimension mismatch: "
                f"proprio_dim={proprio.shape[-1]}, center={center.numel()}, scale={scale.numel()}"
            )

        if mode == "z-score":
            out = (proprio - center) / (scale + 1e-8)
            if self.proprio_zscore_exclude_dims:
                exclude_idx = torch.as_tensor(self.proprio_zscore_exclude_dims, device=proprio.device, dtype=torch.long)
                out = out.clone()
                out.index_copy_(
                    0,
                    exclude_idx,
                    proprio.index_select(0, exclude_idx),
                )
        else:
            input_min, input_max = center, scale
            input_range = input_max - input_min
            valid_range = input_range >= 1e-4
            safe_range = torch.where(valid_range, input_range, torch.ones_like(input_range) * 2.0)
            out = (proprio - input_min) * (2.0 / safe_range) - 1.0
            out = torch.where(valid_range, out, proprio - input_min)
        return torch.clamp(out, -self.proprio_norm_clip, self.proprio_norm_clip)


    def _episode_data_pos(self, episode_index: int) -> int:
        if self._episode_subset_pos is None:
            return int(episode_index)
        try:
            return int(self._episode_subset_pos[int(episode_index)])
        except KeyError as exc:
            raise KeyError(f"Episode {episode_index} is not part of the selected split.") from exc

    def _episode_meta_length(self, episode_index: int) -> int:
        meta_rec = self.meta.episodes[episode_index]
        if "length" in meta_rec:
            return int(meta_rec["length"])
        episode_pos = self._episode_data_pos(episode_index)
        ep_from = int(self.episode_data_index["from"][episode_pos])
        ep_to = int(self.episode_data_index["to"][episode_pos])
        return max(ep_to - ep_from, 0)

    def _teacher_cache_num_frames(self, episode_index: int, video_key: str) -> int:
        if self.online_vjepa:
            return self._episode_meta_length(episode_index)
        if self.teacher_type == "vjepa":
            latent_path = self._vjepa_teacher_paths(episode_index, video_key)["latent"]
        else:
            latent_path = self._dino_teacher_paths(episode_index, video_key)["latent"]
        arr = np.load(latent_path, mmap_mode="r")
        try:
            return int(arr.shape[0])
        finally:
            self._close_numpy_mmap(arr)

    @staticmethod
    def _lmdb_num_frames(lmdb_path: Path) -> int:
        env = lmdb.open(
            str(lmdb_path),
            readonly=True,
            lock=False,
            readahead=False,
            subdir=True,
            max_readers=2048,
        )
        try:
            return max(int(env.stat()["entries"]) - 1, 0)
        finally:
            env.close()

    def _episode_length(self, episode_index: int) -> int:
        cached = self._episode_effective_length_cache.get(int(episode_index))
        if cached is not None:
            return cached

        base_length = self._episode_meta_length(episode_index)
        if self._absolute_action_realign_dataset and base_length >= 2:
            # The dataset-level probe already established that every episode
            # uses the same shifted absolute-action export convention.
            base_length -= 1

        if not self.align_multiview_episode_length or self.num_views <= 1 or base_length <= 0:
            self._episode_effective_length_cache[int(episode_index)] = base_length
            return base_length

        lengths: dict[str, int] = {"meta": int(base_length)}
        for key in self.used_video_keys:
            teacher_len = self._teacher_cache_num_frames(episode_index, key)
            lengths[f"teacher:{key}"] = teacher_len
            if self.pixel_source in {"auto", "dino_frames"}:
                frames_path = self._frame_lmdb_path(episode_index, key)
                if frames_path.exists():
                    lengths[f"lmdb:{key}"] = self._lmdb_num_frames(frames_path)

        effective_length = min(lengths.values()) if lengths else base_length
        effective_length = max(int(effective_length), 0)
        self._episode_effective_length_cache[int(episode_index)] = effective_length
        if effective_length < base_length:
            self._episode_trim_records[int(episode_index)] = lengths
        return effective_length

    def _episode_global_bounds(self, episode_index: int) -> tuple[int, int]:
        episode_pos = self._episode_data_pos(episode_index)
        return int(self.episode_data_index["from"][episode_pos]), int(self.episode_data_index["to"][episode_pos])

    def _iter_selected_episode_indices(self) -> Iterator[int]:
        if self.episodes is not None:
            for episode_index in self.episodes:
                yield int(episode_index)
            return
        for _k, value in self.meta.episodes.items():
            yield int(value["episode_index"])

    def _check_span_payload_exists(self, episode_index: int, start_frame: int, end_frame: int) -> bool:
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        latent_chunk_root = self.latent_path / f"chunk-{episode_chunk:03d}"
        for key in self.used_video_keys:
            latent_file = latent_chunk_root / key / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
            if not latent_file.exists():
                raise FileNotFoundError(f"Missing latent span file: {latent_file}")
        return True

    def _build_fixed_chunk_samples(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        need_span_payload = self.return_latents
        for episode_index in self._iter_selected_episode_indices():
            value = self.meta.episodes[episode_index]
            tasks = value.get("tasks", [])
            episode_length = self._episode_length(episode_index)
            if episode_length <= 0:
                continue
            if not self._check_episode_assets(episode_index):
                continue

            start_frame = 0
            end_frame = episode_length
            if need_span_payload and not self._check_span_payload_exists(episode_index, start_frame, end_frame):
                if self.allow_missing_latents:
                    continue
                raise FileNotFoundError(
                    f"Missing span payload for episode={episode_index}, start={start_frame}, end={end_frame}"
                )
            out.append(
                {
                    "episode_index": episode_index,
                    "tasks": tasks,
                    "episode_length": episode_length,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                }
            )
        return out

    def _uses_absolute_action_component(self) -> bool:
        """Whether this dataset's stored action component is absolute qpos/EEF."""
        if self.robotwin_action_space == "joint":
            return self.robotwin_qpos_action_mode == "abs_qpos"
        # EEF datasets store absolute poses; _gather_chunk_actions() converts
        # them to relative poses only after an anchor has been sampled.
        return self.robotwin_action_space == "eef"

    def _maybe_realign_absolute_actions(
        self,
        episode_index: int,
        episode_action: torch.Tensor,
        episode_state: torch.Tensor | None,
    ) -> torch.Tensor:
        """Correct datasets whose absolute action was recorded one frame late.

        Some datasets contain the current state in both columns:
        ``observation.state[t] == action[t]``.  For absolute qpos/EEF data,
        the intended supervised pair is ``state[t] -> action[t]`` where the
        action is the next target, so the stored action sequence must be
        shifted left by one frame: ``action[t-1] = action[t]``.  The original
        action[0] is discarded and the terminal action frame is removed.
        """
        if not self.auto_realign_absolute_actions or not self._uses_absolute_action_component():
            return episode_action
        if episode_state is None or episode_action.ndim != 2 or episode_state.ndim != 2:
            return episode_action
        if episode_action.shape != episode_state.shape or episode_action.shape[0] < 2:
            return episode_action

        if not self._absolute_action_realign_dataset:
            return episode_action

        # Drop the source action[0].  The remaining sequence is assigned to
        # destination indices 0..T-2, i.e. realigned[t-1] = stored_action[t].
        # This also removes the terminal action frame with no next state.
        return episode_action[1:]

    def _initialize_absolute_action_realign(self) -> None:
        """Probe one episode and apply the same alignment policy dataset-wide."""
        if (
            not self.auto_realign_absolute_actions
            or not self._uses_absolute_action_component()
            or not self._has_proprio
        ):
            return

        episode_indices = self.episodes if self.episodes is not None else range(self.meta.total_episodes)
        for episode_index in episode_indices:
            ep_start, ep_end = self._episode_global_bounds(int(episode_index))
            episode_action = self._hf_action_view[ep_start:ep_end]["action"]
            episode_state = self._hf_state_view[ep_start:ep_end]["observation.state"]
            if not torch.is_tensor(episode_action):
                episode_action = torch.as_tensor(episode_action)
            if not torch.is_tensor(episode_state):
                episode_state = torch.as_tensor(episode_state)
            if (
                episode_action.ndim != 2
                or episode_state.ndim != 2
                or episode_action.shape != episode_state.shape
                or episode_action.shape[0] < 2
            ):
                continue

            same_frame = torch.isclose(
                episode_action,
                episode_state.to(dtype=episode_action.dtype),
                atol=self.absolute_action_realign_atol,
                rtol=self.absolute_action_realign_rtol,
            ).all(dim=-1)
            ratio = float(same_frame.float().mean().item())
            self._absolute_action_realign_same_frame_ratio = ratio
            self._absolute_action_realign_dataset = ratio >= self.absolute_action_realign_ratio
            if self._absolute_action_realign_dataset:
                print(
                    "[dataset-align] repo=%s: probe episode=%d same-frame ratio=%.4f; "
                    "applying action[t-1]=action[t] dataset-wide and removing terminal ticks."
                    % (self.repo_id, int(episode_index), ratio)
                )
            return

        print(
            "[dataset-align] repo=%s: no compatible episode found for absolute action alignment probe."
            % self.repo_id
        )

    def _action_temporal_stride(self) -> int:
        """Raw-frame stride for absolute action timelines (phase is always 0)."""
        return self.abs_action_downsample_stride if self._uses_absolute_action_component() else 1

    def _enumerate_episode_start_frames(self, episode_length: int) -> list[int]:
        stride = max(int(self.chunk_stride), 1) * self._action_temporal_stride()
        return list(range(0, episode_length, stride))

    def _build_frame_anchor_samples(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        need_span_payload = self.return_latents
        for episode_index in self._iter_selected_episode_indices():
            value = self.meta.episodes[episode_index]
            tasks = value.get("tasks", [])
            episode_length = self._episode_length(episode_index)
            if episode_length <= 0:
                continue
            if not self._check_episode_assets(episode_index):
                continue

            if need_span_payload and not self._check_span_payload_exists(episode_index, 0, episode_length):
                if self.allow_missing_latents:
                    continue
                raise FileNotFoundError(
                    f"Missing span payload for episode={episode_index}, start=0, end={episode_length}"
                )

            for start_frame in self._enumerate_episode_start_frames(episode_length):
                out.append(
                    {
                        "episode_index": episode_index,
                        "tasks": tasks,
                        "episode_length": episode_length,
                        "start_frame": start_frame,
                    }
                )
        return out

    def _check_episode_assets(self, episode_index: int) -> bool:
        try:
            for key in self.used_video_keys:
                if self.online_vjepa:
                    video_path = self.root / self.meta.get_video_file_path(episode_index, key)
                    if not video_path.is_file():
                        raise FileNotFoundError(video_path)
                elif self.teacher_type == "vjepa":
                    self._check_single_vjepa_payload_exists(episode_index, key)
                else:
                    self._check_single_dino_payload_exists(episode_index, key)
                if self.pixel_source == "dino_frames":
                    frames_path = self._frame_lmdb_path(episode_index, key)
                    if not frames_path.exists():
                        raise FileNotFoundError(f"Missing cached frames: {frames_path}")
        except FileNotFoundError as exc:
            prefix = "VJEPA" if self.teacher_type == "vjepa" else "DINO"
            raise FileNotFoundError(f"Missing {prefix}/frame payload for episode {episode_index} and key {key}: {exc}") from exc
        return True

    def _dino_teacher_prefix(self, episode_index: int, video_key: str) -> Path:
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        return self.dino_path / f"chunk-{episode_chunk:03d}" / video_key / f"episode_{episode_index:06d}.dinov2_teacher"

    def _dino_teacher_paths(self, episode_index: int, video_key: str) -> dict[str, Path]:
        prefix = self._dino_teacher_prefix(episode_index, video_key)
        return {
            "latent": Path(str(prefix) + ".latent.npy"),
            "frame_ids": Path(str(prefix) + ".frame_ids.npy"),
            "meta": Path(str(prefix) + ".meta.json"),
        }

    def _check_single_dino_payload_exists(self, episode_index: int, video_key: str) -> None:
        paths = self._dino_teacher_paths(episode_index, video_key)
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing DINO mmap cache files: {missing}")

    def _load_single_dino_payload(self, episode_index: int, video_key: str) -> dict[str, Any]:
        paths = self._dino_teacher_paths(episode_index, video_key)
        self._check_single_dino_payload_exists(episode_index, video_key)
        with open(paths["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
        return {
            "latent": np.load(paths["latent"], mmap_mode="r"),
            "frame_ids": np.load(paths["frame_ids"], mmap_mode="r"),
            "input_hw": tuple(meta["input_hw"]),
            "patch_size": int(meta.get("patch_size", 14)),
            "model_name": meta.get("model_name", ""),
            "fps": float(meta.get("fps", 0.0)),
            "ori_fps": float(meta.get("ori_fps", 0.0)),
        }

    def _load_dino_episode(self, episode_index: int) -> dict[str, dict[str, Any]]:
        return self._load_teacher_episode_cached(episode_index, teacher_type="dino")

    def _vjepa_teacher_prefix(self, episode_index: int, video_key: str) -> Path:
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        return self.vjepa_path / f"chunk-{episode_chunk:03d}" / video_key / f"episode_{episode_index:06d}.vjepa2_teacher"

    def _vjepa_teacher_paths(self, episode_index: int, video_key: str) -> dict[str, Path]:
        prefix = self._vjepa_teacher_prefix(episode_index, video_key)
        return {
            "latent": Path(str(prefix) + ".latent.npy"),
            "frame_ids": Path(str(prefix) + ".frame_ids.npy"),
            "meta": Path(str(prefix) + ".meta.json"),
        }

    def _check_single_vjepa_payload_exists(self, episode_index: int, video_key: str) -> None:
        paths = self._vjepa_teacher_paths(episode_index, video_key)
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing VJEPA mmap cache files: {missing}")

    def _load_single_vjepa_payload(self, episode_index: int, video_key: str) -> dict[str, Any]:
        paths = self._vjepa_teacher_paths(episode_index, video_key)
        self._check_single_vjepa_payload_exists(episode_index, video_key)
        with open(paths["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
        return {
            "latent": np.load(paths["latent"], mmap_mode="r"),
            "frame_ids": np.load(paths["frame_ids"], mmap_mode="r"),
            "input_hw": tuple(meta["input_hw"]),
            "patch_size": int(meta.get("patch_size", 16)),
            "tubelet_size": int(meta.get("tubelet_size", 2)),
            "pair_mode": str(meta.get("pair_mode", "prev_or_self")),
            "encode_mode": str(meta.get("encode_mode", "")),
            "tail_frame_ids": meta.get("tail_frame_ids", None),
            "pair_frame_delta": int(meta.get("pair_frame_delta", 1)),
            "model_name": meta.get("model_name", ""),
            "fps": float(meta.get("fps", 0.0)),
            "ori_fps": float(meta.get("ori_fps", 0.0)),
        }

    def _load_vjepa_episode(self, episode_index: int) -> dict[str, dict[str, Any]]:
        return self._load_teacher_episode_cached(episode_index, teacher_type="vjepa")

    @staticmethod
    def _close_numpy_mmap(value: Any) -> None:
        mmap_obj = getattr(value, "_mmap", None)
        if mmap_obj is None:
            return
        try:
            mmap_obj.close()
        except Exception:
            pass

    def _close_teacher_payload(self, payloads: Mapping[str, Mapping[str, Any]]) -> None:
        for payload in payloads.values():
            latent = payload.get("latent")
            frame_ids = payload.get("frame_ids")
            self._close_numpy_mmap(latent)
            self._close_numpy_mmap(frame_ids)

    def _load_teacher_episode_cached(self, episode_index: int, *, teacher_type: str) -> dict[str, dict[str, Any]]:
        cached = self._teacher_payload_cache.get(int(episode_index))
        if cached is not None:
            self._teacher_payload_cache.move_to_end(int(episode_index))
            return cached

        if teacher_type == "vjepa":
            payloads = {key: self._load_single_vjepa_payload(episode_index, key) for key in self.used_video_keys}
        elif teacher_type == "dino":
            payloads = {key: self._load_single_dino_payload(episode_index, key) for key in self.used_video_keys}
        else:
            raise ValueError(f"Unsupported teacher_type for payload cache: {teacher_type}")

        if self.teacher_payload_cache_size > 0:
            self._teacher_payload_cache[int(episode_index)] = payloads
            while len(self._teacher_payload_cache) > self.teacher_payload_cache_size:
                _old_episode, old_payloads = self._teacher_payload_cache.popitem(last=False)
                self._close_teacher_payload(old_payloads)
        return payloads

    def _maybe_load_latent_span(self, episode_index: int, start_frame: int, end_frame: int) -> Optional[dict[str, Any]]:
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        latent_chunk_root = self.latent_path / f"chunk-{episode_chunk:03d}"
        out: dict[str, Any] = {}
        for key in self.used_video_keys:
            latent_file = latent_chunk_root / key / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
            if not latent_file.exists():
                if self.allow_missing_latents:
                    return None
                raise FileNotFoundError(f"Missing latent span file: {latent_file}")
            out[key] = torch.load(latent_file, weights_only=False)
        return out

    def _load_text_emb_for_task(self, task_text: str) -> Optional[torch.Tensor]:
        prompt_text = _apply_instruction_template(task_text, self.instruction_template)
        candidate_paths: list[Path] = []
        tried_labels: list[str] = []

        if self.text_emb_index is not None:
            prompt_key = _prompt_clean(prompt_text)
            raw_key = _prompt_clean(task_text)
            for filename in (
                self.text_emb_index["prompt_to_file"].get(prompt_key),
                self.text_emb_index["raw_to_file"].get(raw_key),
            ):
                if filename:
                    path = self.text_emb_path / filename
                    if path not in candidate_paths:
                        candidate_paths.append(path)
                        tried_labels.append(filename)

        # Legacy fallback for old slug-keyed exports.
        candidate_slugs = [_text_to_slug(prompt_text)]
        raw_slug = _text_to_slug(task_text)
        if raw_slug not in candidate_slugs:
            candidate_slugs.append(raw_slug)
        for slug in candidate_slugs:
            path = self.text_emb_path / f"{slug}.pt"
            if path not in candidate_paths:
                candidate_paths.append(path)
                tried_labels.append(f"{slug}.pt")

        # Deterministic hashed fallback for partially migrated directories.
        hashed_path = self.text_emb_path / f"{_text_to_hash(prompt_text)}.pt"
        if hashed_path not in candidate_paths:
            candidate_paths.append(hashed_path)
            tried_labels.append(hashed_path.name)

        text_file = next((path for path in candidate_paths if path.exists()), None)
        if text_file is None:
            if self.allow_missing_latents:
                return None
            raise FileNotFoundError(
                f"Missing text embedding under {self.text_emb_path}. "
                f"Tried files: {tried_labels}"
            )

        payload = torch.load(text_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            text_emb = torch.as_tensor(payload["text_emb"])
        else:
            text_emb = torch.as_tensor(payload)
        if self.text_emb_max_tokens > 0:
            text_emb = text_emb[: self.text_emb_max_tokens]
        text_emb = text_emb.contiguous()

        if self.empty_emb is not None and torch.rand(1).item() < self.cfg_prob:
            empty_emb = torch.as_tensor(self.empty_emb, dtype=text_emb.dtype)
            if self.text_emb_max_tokens > 0:
                empty_emb = empty_emb[: self.text_emb_max_tokens]
            return empty_emb.contiguous()
        return text_emb

    @staticmethod
    def _payload_tokens_to_parts(seq: torch.Tensor, input_hw: Sequence[int], patch_size: int) -> dict[str, torch.Tensor]:
        if seq.ndim != 3:
            raise ValueError(f"Expected DINO seq [T,L,D], got {tuple(seq.shape)}")
        input_h, input_w = int(input_hw[0]), int(input_hw[1])
        patch_h = input_h // int(patch_size)
        patch_w = input_w // int(patch_size)
        num_spatial = patch_h * patch_w
        total_tokens = int(seq.shape[1])
        num_extra = total_tokens - num_spatial
        if num_extra < 1:
            raise ValueError(
                f"Invalid token layout: total={total_tokens}, spatial={num_spatial}, input_hw={input_hw}, patch={patch_size}"
            )
        num_registers = num_extra - 1
        cls = seq[:, :1, :]
        registers = seq[:, 1 : 1 + num_registers, :] if num_registers > 0 else seq[:, 0:0, :]
        spatial = seq[:, 1 + num_registers :, :]
        return {
            "cls": cls.contiguous(),
            "registers": registers.contiguous(),
            "spatial": spatial.contiguous(),
            "num_registers": num_registers,
            "num_spatial": num_spatial,
        }

    @staticmethod
    def _take_payload_latent(
        payload: Mapping[str, Any],
        positions: torch.Tensor,
        *,
        zero_pad_oob: bool = False,
        return_oob_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        latent = payload["latent"]
        index = positions.detach().cpu().numpy()
        max_idx = int(latent.shape[0]) - 1
        if max_idx < 0:
            raise ValueError("Teacher latent payload is empty")
        oob_mask_np = (index < 0) | (index > max_idx)
        if zero_pad_oob and np.any(oob_mask_np):
            safe_index = np.clip(index, 0, max_idx)
            value = np.array(latent[safe_index], copy=True)
            value[oob_mask_np] = 0
        else:
            value = np.array(latent[index], copy=True)
        tensor = torch.from_numpy(value)
        if return_oob_mask:
            return tensor, torch.from_numpy(np.asarray(oob_mask_np, dtype=np.bool_))
        return tensor

    @staticmethod
    def _payload_frame_ids(payload: Mapping[str, Any]) -> torch.Tensor:
        return torch.from_numpy(np.array(payload["frame_ids"], dtype=np.int64, copy=True))

    @staticmethod
    def _payload_teacher_frame_ids(payload: Mapping[str, Any]) -> torch.Tensor:
        tail_frame_ids = payload.get("tail_frame_ids")
        if tail_frame_ids is not None:
            return torch.from_numpy(np.array(tail_frame_ids, dtype=np.int64, copy=True))
        frame_ids = np.array(payload["frame_ids"], dtype=np.int64, copy=True)
        pair_mode = str(payload.get("pair_mode", "prev_or_self"))
        if pair_mode == "single_frame":
            return torch.from_numpy(frame_ids)
        if pair_mode == "fixed_delta":
            pair_frame_delta = int(payload.get("pair_frame_delta", 1))
            return torch.from_numpy(frame_ids + pair_frame_delta)
        return torch.from_numpy(frame_ids)

    @staticmethod
    def _payload_uses_single_frame_vjepa(payload: Mapping[str, Any]) -> bool:
        pair_mode = str(payload.get("pair_mode", "prev_or_self")).strip().lower()
        encode_mode = str(payload.get("encode_mode", "")).strip().lower()
        return pair_mode == "single_frame" or encode_mode == "single_frame"

    @staticmethod
    def _pool_future_tensor(x: torch.Tensor, teacher_is_pad: torch.Tensor, pool_size: int) -> torch.Tensor:
        if pool_size <= 1:
            return x
        if x.ndim < 2:
            raise ValueError(f"Expected future tensor with time dimension, got {tuple(x.shape)}")
        steps = int(x.shape[0])
        if steps % pool_size != 0:
            raise ValueError(f"Cannot pool {steps} future steps with pool_size={pool_size}")
        groups = steps // pool_size
        value = x.float().reshape(groups, pool_size, *x.shape[1:])
        # Do not average padded zero targets into valid pooled teachers.
        valid = (~teacher_is_pad.to(dtype=torch.bool)).reshape(groups, pool_size)
        while valid.ndim < value.ndim:
            valid = valid.unsqueeze(-1)
        valid_f = valid.to(dtype=value.dtype, device=value.device)
        denom = valid_f.sum(dim=1).clamp(min=1.0)
        return (value * valid_f).sum(dim=1) / denom

    def _pool_future_teacher_outputs(
        self,
        teacher_parts: dict[str, torch.Tensor],
        teacher_is_pad: torch.Tensor,
        teacher_frame_ids: torch.Tensor,
        teacher_frame_offsets_raw: Optional[torch.Tensor] = None,
    ) -> tuple:
        if self.future_pool_size <= 1:
            return teacher_parts, teacher_is_pad, teacher_frame_ids, teacher_frame_offsets_raw

        pool_size = int(self.future_pool_size)
        steps = int(teacher_is_pad.shape[0])
        if steps % pool_size != 0:
            raise ValueError(f"Cannot pool {steps} teacher steps with pool_size={pool_size}")
        groups = steps // pool_size

        pooled_parts = dict(teacher_parts)
        for key in ("dino_cls", "dino_registers", "dino_spatial", "dino_dense", "teacher_full"):
            if key in pooled_parts:
                pooled_parts[key] = self._pool_future_tensor(pooled_parts[key], teacher_is_pad, pool_size).to(
                    dtype=pooled_parts[key].dtype
                )

        grouped_pad = teacher_is_pad.to(dtype=torch.bool).reshape(groups, pool_size).all(dim=1)
        grouped_frame_ids = teacher_frame_ids.reshape(groups, pool_size)[:, -1].contiguous()
        grouped_offsets = None
        if teacher_frame_offsets_raw is not None:
            grouped_offsets = teacher_frame_offsets_raw.reshape(groups, pool_size)[:, -1].contiguous()
        return pooled_parts, grouped_pad.contiguous(), grouped_frame_ids, grouped_offsets

    def _maybe_force_last_future_supervise(
        self,
        teacher_is_pad: torch.Tensor,
        overflow_mask: torch.Tensor,
        semantic_teacher_offsets: Optional[torch.Tensor] = None,
        last_valid_frame_id: Optional[int] = None,
    ) -> torch.Tensor:
        if not self.force_last_frame_supervise or teacher_is_pad.numel() == 0:
            return teacher_is_pad
        overflow_mask = overflow_mask.to(dtype=torch.bool)
        if overflow_mask.numel() != teacher_is_pad.numel() or not overflow_mask.any():
            return teacher_is_pad

        first_overflow = int(torch.nonzero(overflow_mask, as_tuple=False)[0].item())
        if first_overflow <= 0:
            return teacher_is_pad
        if not bool(teacher_is_pad[first_overflow]):
            return teacher_is_pad
        if semantic_teacher_offsets is not None and last_valid_frame_id is not None:
            prev_target_offset = int(semantic_teacher_offsets[first_overflow - 1].item())
            if int(last_valid_frame_id) <= prev_target_offset:
                return teacher_is_pad

        teacher_is_pad = teacher_is_pad.clone()
        teacher_is_pad[first_overflow] = False
        return teacher_is_pad

    def _resolve_chunk_positions(
        self,
        frame_ids: torch.Tensor,
        start_frame: int,
        *,
        teacher_payload: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, torch.Tensor]:
        if frame_ids.numel() == 0:
            raise RuntimeError("Empty DINO frame_ids encountered")
        pixel_pos_desired = int(torch.searchsorted(frame_ids, torch.tensor(start_frame, dtype=torch.long)).item())
        pixel_pos = min(pixel_pos_desired, frame_ids.numel() - 1)
        pixel_is_pad = torch.tensor(pixel_pos_desired != pixel_pos, dtype=torch.bool)

        semantic_teacher_offsets = torch.as_tensor(self.teacher_target_frame_offsets, dtype=torch.long)
        search_teacher_offsets = torch.as_tensor(self.teacher_frame_offsets, dtype=torch.long)
        if (
            self.teacher_type == "vjepa"
            and teacher_payload is not None
            and self._payload_uses_single_frame_vjepa(teacher_payload)
        ):
            # Single-frame VJEPA caches are indexed by the actual encoded frame ids,
            # so future supervision should search directly on semantic target tails
            # (e.g. +8,+16,+24,+32) instead of legacy pair heads (+4,+12,+20,+28).
            search_teacher_offsets = semantic_teacher_offsets

        if self.action_frame_ratio is not None or self.full_horizon_teacher_coverage:
            # Map desired absolute frame IDs into cache positions via searchsorted.
            # This is robust to non-uniform cache spacing (e.g. target_fps sub-sampling).
            if self.teacher_type == "vjepa" and self.use_runtime_current_vjepa_anchor:
                anchor_frame_id = torch.tensor(start_frame, dtype=torch.long)
            else:
                anchor_frame_id = frame_ids[pixel_pos]
            desired_frame_ids = anchor_frame_id + search_teacher_offsets
            teacher_pos_desired = torch.searchsorted(frame_ids, desired_frame_ids)
            teacher_pos = torch.clamp(teacher_pos_desired, max=frame_ids.numel() - 1)
            # Pad if the target frame is beyond the cache or not an exact hit.
            teacher_is_pad = (teacher_pos_desired >= frame_ids.numel()) | (
                frame_ids[teacher_pos] != desired_frame_ids
            )
            teacher_is_pad = self._maybe_force_last_future_supervise(
                teacher_is_pad,
                desired_frame_ids > frame_ids[-1],
                semantic_teacher_offsets=semantic_teacher_offsets,
                last_valid_frame_id=int(frame_ids[-1].item()),
            )
        else:
            teacher_pos_desired = torch.tensor(pixel_pos, dtype=torch.long) + search_teacher_offsets
            teacher_pos = torch.clamp(teacher_pos_desired, max=frame_ids.numel() - 1)
            teacher_is_pad = teacher_pos_desired != teacher_pos
            teacher_is_pad = self._maybe_force_last_future_supervise(
                teacher_is_pad,
                teacher_pos_desired >= frame_ids.numel(),
                semantic_teacher_offsets=semantic_teacher_offsets,
                last_valid_frame_id=int(frame_ids[-1].item()),
            )

        if self.teacher_type == "vjepa" and self.use_runtime_current_vjepa_anchor:
            pixel_is_pad = torch.tensor(False, dtype=torch.bool)
        image_is_pad = torch.cat([pixel_is_pad.view(1), teacher_is_pad], dim=0)
        return {
            "pixel_pos": torch.tensor(pixel_pos, dtype=torch.long),
            "teacher_pos": teacher_pos.to(dtype=torch.long),
            "image_is_pad": image_is_pad.to(dtype=torch.bool),
            "teacher_is_pad": teacher_is_pad.to(dtype=torch.bool),
            "teacher_frame_offsets_raw": semantic_teacher_offsets,
        }

    def _merge_dino_across_views(
        self,
        dino_payloads: Mapping[str, Mapping[str, Any]],
        current_position: torch.Tensor,
        teacher_positions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        cls_views, reg_views, spatial_views, dense_views, full_views = [], [], [], [], []
        anchor_cls_views, anchor_reg_views, anchor_spatial_views = [], [], []
        num_registers = None
        num_spatial = None
        teacher_oob_merged = None
        for key in self.used_video_keys:
            payload = dino_payloads[key]
            current_seq = self._take_payload_latent(payload, current_position, zero_pad_oob=True)
            current_parts = self._payload_tokens_to_parts(
                seq=current_seq,
                input_hw=payload["input_hw"],
                patch_size=int(payload.get("patch_size", 14)),
            )
            seq, teacher_oob = self._take_payload_latent(
                payload,
                teacher_positions,
                zero_pad_oob=True,
                return_oob_mask=True,
            )
            parts = self._payload_tokens_to_parts(
                seq=seq,
                input_hw=payload["input_hw"],
                patch_size=int(payload.get("patch_size", 14)),
            )
            anchor_cls_views.append(current_parts["cls"])
            anchor_reg_views.append(current_parts["registers"])
            anchor_spatial_views.append(current_parts["spatial"])
            cls = parts["cls"]
            regs = parts["registers"]
            spatial = parts["spatial"]
            dense = torch.cat([regs, spatial], dim=1)
            full = torch.cat([cls, regs, spatial], dim=1)
            cls_views.append(cls)
            reg_views.append(regs)
            spatial_views.append(spatial)
            dense_views.append(dense)
            full_views.append(full)
            if num_registers is None:
                num_registers = int(parts["num_registers"])
            if num_spatial is None:
                num_spatial = int(parts["num_spatial"])
            teacher_oob_merged = teacher_oob if teacher_oob_merged is None else (teacher_oob_merged | teacher_oob)
        dino_dtype = torch.bfloat16
        anchor_dino_cls = torch.cat(anchor_cls_views, dim=1).squeeze(0).to(dtype=dino_dtype)
        anchor_dino_registers = torch.cat(anchor_reg_views, dim=1).squeeze(0).to(dtype=dino_dtype)
        anchor_dino_spatial = torch.cat(anchor_spatial_views, dim=1).squeeze(0).to(dtype=dino_dtype)
        dino_cls = torch.cat(cls_views, dim=1).to(dtype=dino_dtype)
        dino_registers = torch.cat(reg_views, dim=1).to(dtype=dino_dtype)
        dino_spatial = torch.cat(spatial_views, dim=1).to(dtype=dino_dtype)
        dino_dense = torch.cat(dense_views, dim=1).to(dtype=dino_dtype)
        teacher_full = torch.cat(full_views, dim=1).to(dtype=dino_dtype)
        return {
            "anchor_dino_cls": anchor_dino_cls,
            "anchor_dino_registers": anchor_dino_registers,
            "anchor_dino_spatial": anchor_dino_spatial,
            "dino_cls": dino_cls,
            "dino_registers": dino_registers,
            "dino_spatial": dino_spatial,
            "dino_dense": dino_dense,
            "teacher_full": teacher_full,
            "num_registers_per_view": torch.tensor(num_registers, dtype=torch.long),
            "num_spatial_per_view": torch.tensor(num_spatial, dtype=torch.long),
        }, (
            teacher_oob_merged
            if teacher_oob_merged is not None
            else torch.zeros(teacher_positions.shape, dtype=torch.bool)
        )

    def _merge_vjepa_across_views(
        self,
        vjepa_payloads: Mapping[str, Mapping[str, Any]],
        current_position: torch.Tensor,
        teacher_positions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """VJEPA latents are [T, N_s, D] — all spatial, no CLS/registers."""
        spatial_views, dense_views, full_views = [], [], []
        anchor_spatial_views = []
        num_spatial = None
        teacher_oob_merged = None
        for key in self.used_video_keys:
            payload = vjepa_payloads[key]
            seq, teacher_oob = self._take_payload_latent(
                payload,
                teacher_positions,
                zero_pad_oob=True,
                return_oob_mask=True,
            )
            teacher_spatial = seq.contiguous()
            if self.use_runtime_current_vjepa_anchor:
                feat_dim = int(payload["latent"].shape[-1])
                num_spatial_tokens = int(payload["latent"].shape[1])
                anchor_spatial_views.append(
                    torch.zeros((1, num_spatial_tokens, feat_dim), dtype=teacher_spatial.dtype)
                )
            else:
                current_seq = self._take_payload_latent(payload, current_position, zero_pad_oob=True)
                anchor_spatial_views.append(current_seq.contiguous())
            spatial_views.append(teacher_spatial)
            dense_views.append(teacher_spatial)   # dense = spatial (no reg prefix)
            full_views.append(teacher_spatial)    # full = spatial (no cls/reg)
            if num_spatial is None:
                num_spatial = int(teacher_spatial.shape[1])
            teacher_oob_merged = teacher_oob if teacher_oob_merged is None else (teacher_oob_merged | teacher_oob)

        dino_dtype = torch.bfloat16
        feat_dim = spatial_views[0].shape[-1]
        empty_cls = torch.empty(1, 0, feat_dim, dtype=dino_dtype)
        empty_regs = torch.empty(1, 0, feat_dim, dtype=dino_dtype)

        anchor_dino_cls = empty_cls.squeeze(0)
        anchor_dino_registers = empty_regs.squeeze(0)
        anchor_dino_spatial = torch.cat(anchor_spatial_views, dim=1).squeeze(0).to(dtype=dino_dtype)

        T = int(spatial_views[0].shape[0])
        dino_cls = empty_cls.expand(T, -1, -1)
        dino_registers = empty_regs.expand(T, -1, -1)
        dino_spatial = torch.cat(spatial_views, dim=1).to(dtype=dino_dtype)
        dino_dense = torch.cat(dense_views, dim=1).to(dtype=dino_dtype)
        teacher_full = torch.cat(full_views, dim=1).to(dtype=dino_dtype)

        return {
            "anchor_dino_cls": anchor_dino_cls,
            "anchor_dino_registers": anchor_dino_registers,
            "anchor_dino_spatial": anchor_dino_spatial,
            "dino_cls": dino_cls,
            "dino_registers": dino_registers,
            "dino_spatial": dino_spatial,
            "dino_dense": dino_dense,
            "teacher_full": teacher_full,
            "num_registers_per_view": torch.tensor(0, dtype=torch.long),
            "num_spatial_per_view": torch.tensor(num_spatial, dtype=torch.long),
        }, (
            teacher_oob_merged
            if teacher_oob_merged is not None
            else torch.zeros(teacher_positions.shape, dtype=torch.bool)
        )

    def _ffprobe_stream(self, video_path: Path) -> tuple[int, int, float]:
        key = str(video_path)
        cached = self._video_stream_cache.get(key)
        if cached is not None:
            return cached
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
            "-of", "json", str(video_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
        payload = json.loads(proc.stdout)
        stream = payload["streams"][0]

        def _parse_rate(value: str | None) -> float:
            if not value or value == "0/0":
                return 0.0
            if "/" in value:
                num, den = value.split("/", 1)
                den_f = float(den)
                return 0.0 if den_f == 0 else float(num) / den_f
            return float(value)

        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        fps = _parse_rate(stream.get("avg_frame_rate"))
        if fps <= 0:
            fps = _parse_rate(stream.get("r_frame_rate"))
        if fps <= 0:
            fps = float(self.meta.fps)
        out = (width, height, fps)
        self._video_stream_cache[key] = out
        return out

    def _read_video_frame_ffmpeg(self, video_path: Path, frame_idx: int) -> np.ndarray:
        width, height, fps = self._ffprobe_stream(video_path)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"ffprobe returned invalid size for {video_path}")
        time_sec = max(float(frame_idx) / max(float(fps), 1e-6), 0.0)
        if self.mp4_decoder == "libdav1d":
            decoders = [["-c:v", "libdav1d"]]
        elif self.mp4_decoder == "auto":
            decoders = [["-c:v", "libdav1d"], []]
        else:
            raise ValueError(f"Unsupported mp4_decoder={self.mp4_decoder}")

        last_err = ""
        for decoder_args in decoders:
            cmd = [
                "ffmpeg", "-v", "error", "-nostdin",
                "-ss", f"{time_sec:.6f}",
                *decoder_args,
                "-i", str(video_path),
                "-frames:v", "1",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            raw = proc.stdout
            expected = width * height * 3
            if proc.returncode == 0 and len(raw) >= expected:
                raw = raw[:expected]
                return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            last_err = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}. Last stderr: {last_err.strip()}")

    def _read_video_frame_pyav(self, video_path: Path, frame_idx: int) -> np.ndarray:
        """Read one RGB frame through the same PyAV family of path as OpenPI.

        The old implementation launches a new ``ffmpeg`` process for every
        view/frame request.  At three views per sample that startup + random
        seek cost dominates an MP4 speed test.  LeRobot/OpenPI decodes through
        PyAV in-process, so do the same here.  A container is intentionally
        local to this call: dataloader workers are forked and PyAV container
        instances are not safe to share across worker processes.
        """
        try:
            import av
        except ImportError as exc:
            raise ImportError("mp4_decoder=pyav requires the 'av' package") from exc

        target_time = max(float(frame_idx) / max(float(self.meta.fps), 1e-6), 0.0)
        with av.open(str(video_path), mode="r") as container:
            stream = container.streams.video[0]
            if stream.time_base is None:
                raise RuntimeError(f"PyAV video stream has no time base: {video_path}")
            target_pts = int(target_time / float(stream.time_base))
            container.seek(target_pts, stream=stream, any_frame=False, backward=True)
            nearest_before: np.ndarray | None = None
            nearest_before_time = -float("inf")
            for decoded in container.decode(stream):
                if decoded.pts is None:
                    continue
                decoded_time = float(decoded.pts * stream.time_base)
                rgb = decoded.to_ndarray(format="rgb24")
                if decoded_time >= target_time - self.tolerance_s:
                    return np.ascontiguousarray(rgb)
                if decoded_time > nearest_before_time:
                    nearest_before, nearest_before_time = rgb, decoded_time
            if nearest_before is not None:
                return np.ascontiguousarray(nearest_before)
        raise RuntimeError(f"PyAV could not decode frame {frame_idx} from {video_path}")

    def _read_video_frames_pyav_sequential(self, video_path: Path, frame_indices: Sequence[int]) -> list[np.ndarray]:
        """Seek once and decode the requested temporal span; retain selected RGB only."""
        if not frame_indices:
            return []
        import av

        requested = sorted(set(int(i) for i in frame_indices))
        targets = [max(i / max(float(self.meta.fps), 1e-6), 0.0) for i in requested]
        selected = {}
        with av.open(str(video_path), mode="r") as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            if stream.time_base is None:
                raise RuntimeError(f"PyAV video stream has no time base: {video_path}")
            container.seek(int(targets[0] / float(stream.time_base)),
                           stream=stream, any_frame=False, backward=True)
            position = 0
            last_frame = None
            for decoded in container.decode(stream):
                if decoded.pts is None:
                    continue
                last_frame = decoded
                timestamp = float(decoded.pts * stream.time_base)
                rgb = None
                while position < len(requested) and timestamp >= targets[position] - self.tolerance_s:
                    if rgb is None:
                        rgb = np.ascontiguousarray(decoded.to_ndarray(format="rgb24"))
                    selected[requested[position]] = rgb
                    position += 1
                if position == len(requested):
                    break
            if position < len(requested):
                if last_frame is None:
                    raise RuntimeError(f"PyAV could not decode frames from {video_path}")
                rgb = np.ascontiguousarray(last_frame.to_ndarray(format="rgb24"))
                for frame_index in requested[position:]:
                    selected[frame_index] = rgb
        return [selected[int(i)] for i in frame_indices]

    def _read_video_frame(self, video_path: Path, frame_idx: int) -> np.ndarray:
        if self.mp4_decoder == "pyav":
            return self._read_video_frame_pyav(video_path, frame_idx)
        return self._read_video_frame_ffmpeg(video_path, frame_idx)

    def _resize_frame(self, frame: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("OpenCV is required for pixel resizing") from exc
        h0, w0 = frame.shape[:2]
        scale = max(out_h / h0, out_w / w0)
        rh, rw = int(round(h0 * scale)), int(round(w0 * scale))
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        top = max((rh - out_h) // 2, 0)
        left = max((rw - out_w) // 2, 0)
        return resized[top : top + out_h, left : left + out_w, :]

    def _resize_frame_direct(self, frame: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("OpenCV is required for pixel resizing") from exc
        return cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    def _compose_robotwin_frame(self, frames_by_key: Mapping[str, np.ndarray], out_h: int, out_w: int) -> np.ndarray:
        top_h = (int(out_h) * 2) // 3
        bottom_h = int(out_h) - top_h
        left_w = int(out_w) // 2
        right_w = int(out_w) - left_w
        if top_h <= 0 or bottom_h <= 0 or left_w <= 0 or right_w <= 0:
            raise ValueError(f"Invalid robotwin output size: {(out_h, out_w)}")

        head = self._resize_frame_direct(frames_by_key[self.robotwin_source_video_keys[0]], top_h, int(out_w))
        left = self._resize_frame_direct(frames_by_key[self.robotwin_source_video_keys[1]], bottom_h, left_w)
        right = self._resize_frame_direct(frames_by_key[self.robotwin_source_video_keys[2]], bottom_h, right_w)
        bottom = np.concatenate([left, right], axis=1)
        return np.concatenate([head, bottom], axis=0)

    def _read_robotwin_stitched_frame(self, episode_index: int, frame_idx: int, out_h: int, out_w: int) -> np.ndarray:
        frames_by_key: dict[str, np.ndarray] = {}
        for source_key in self.robotwin_source_video_keys:
            video_rel_path = self.meta.get_video_file_path(episode_index, source_key)
            video_path = self.root / video_rel_path
            frames_by_key[source_key] = self._read_video_frame(video_path, frame_idx)
        return self._compose_robotwin_frame(frames_by_key, out_h, out_w)

    def _frame_lmdb_path(self, episode_index: int, video_key: str) -> Path:
        episode_chunk = self.meta.get_episode_chunk(episode_index)
        return self.lmdb_path / f"chunk-{episode_chunk:03d}" / video_key / f"episode_{episode_index:06d}.frames_jpeg.lmdb"

    @staticmethod
    def _frame_lmdb_key(frame_index: int) -> bytes:
        return f"frame/{frame_index:08d}".encode("ascii")

    def _get_frame_lmdb_env(self, lmdb_path: Path) -> lmdb.Environment:
        key = str(lmdb_path)
        cached = self._frame_lmdb_envs.get(key)
        if cached is not None:
            self._frame_lmdb_envs.move_to_end(key)
            return cached

        env = lmdb.open(
            key,
            readonly=True,
            lock=False,
            readahead=False,
            subdir=True,
            max_readers=2048,
        )
        if self.frame_lmdb_env_cache_size > 0:
            self._frame_lmdb_envs[key] = env
            while len(self._frame_lmdb_envs) > self.frame_lmdb_env_cache_size:
                _old_key, old_env = self._frame_lmdb_envs.popitem(last=False)
                old_env.close()
            return env
        return env

    def _read_lmdb_jpeg_frame(self, lmdb_path: Path, frame_index: int) -> np.ndarray:
        env = self._get_frame_lmdb_env(lmdb_path)
        try:
            with env.begin(buffers=True) as txn:
                payload = txn.get(self._frame_lmdb_key(frame_index))
                if payload is None:
                    raise KeyError(f"Missing JPEG frame {frame_index} in {lmdb_path}")
                with Image.open(io.BytesIO(bytes(payload))) as image:
                    return np.asarray(image.convert("RGB"))
        finally:
            if self.frame_lmdb_env_cache_size <= 0:
                env.close()

    def close(self) -> None:
        while self._teacher_payload_cache:
            _episode_index, payloads = self._teacher_payload_cache.popitem(last=False)
            self._close_teacher_payload(payloads)
        while self._frame_lmdb_envs:
            _lmdb_key, env = self._frame_lmdb_envs.popitem(last=False)
            try:
                env.close()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _load_pixels_for_frame_ids_per_view(
        self,
        episode_index: int,
        raw_frame_ids: Sequence[int],
        dino_payloads: Mapping[str, Mapping[str, Any]],
    ) -> list[torch.Tensor]:
        images: list[torch.Tensor] = []
        for view_idx, key in enumerate(self.used_video_keys):
            target_h, target_w = self.per_view_image_sizes[view_idx]
            payload = dino_payloads[key]
            view_frames: list[torch.Tensor] = []
            for raw_frame_id in raw_frame_ids:
                image_np = None
                if self.pixel_source in {"auto", "dino_frames"}:
                    frames_path = self._frame_lmdb_path(episode_index, key)
                    if frames_path.exists():
                        image_np = self._read_lmdb_jpeg_frame(frames_path, int(raw_frame_id))
                    elif self.pixel_source == "dino_frames":
                        raise FileNotFoundError(f"Missing cached frames: {frames_path}")
                if image_np is None:
                    if self.video_layout == "robotwin":
                        image_np = self._read_robotwin_stitched_frame(episode_index, int(raw_frame_id), target_h, target_w)
                    else:
                        video_rel_path = self.meta.get_video_file_path(episode_index, key)
                        video_path = self.root / video_rel_path
                        image_np = self._read_video_frame(video_path, int(raw_frame_id))
                if self.video_layout == "robotwin":
                    image_np = self._resize_frame_direct(image_np, target_h, target_w)
                elif self.robotwin_current_view_resize_mode == "direct":
                    image_np = self._resize_frame_direct(image_np, target_h, target_w)
                else:
                    image_np = self._resize_frame(image_np, target_h, target_w)
                image_t = torch.from_numpy(np.asarray(image_np)).permute(2, 0, 1).contiguous()
                if not self.pixel_transfer_uint8:
                    image_t = image_t.float() / 255.0
                    if self.pixel_normalize_to_neg1_pos1:
                        image_t = image_t * 2.0 - 1.0
                view_frames.append(image_t)
            if view_frames:
                images.append(torch.stack(view_frames, dim=0))
            else:
                images.append(torch.empty((0, 3, target_h, target_w), dtype=torch.float32))
        return images

    def _load_online_vjepa_pixels(self, episode_index: int, frame_ids: list[int]):
        """Read two-frame teacher clips and reuse the current RGB for DINO."""
        single_frame = self.online_vjepa_single_frame
        clip_ids = frame_ids if single_frame else [index for frame in frame_ids for index in (max(frame - 1, 0), frame)]
        requested = sorted(set(clip_ids))
        views = []
        for key, (height, width) in zip(self.used_video_keys, self.per_view_image_sizes):
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            frames = self._read_video_frames_pyav_sequential(video_path, requested)
            if single_frame:
                # Match the JPEG frames read by both RoboTwin encoders from LMDB.
                # Compress at the original resolution before resizing.
                from tools.preprocess_lmdb import encode_jpeg_rgb

                jpeg_frames = []
                for frame in frames:
                    with Image.open(io.BytesIO(encode_jpeg_rgb(frame, quality=95, subsampling=0))) as image:
                        jpeg_frames.append(np.asarray(image.convert("RGB")))
                frames = jpeg_frames
            resized = {
                index: self._resize_frame_direct(frame, height, width)
                for index, frame in zip(requested, frames)
            }
            clips = np.stack([resized[index] for index in clip_ids])
            views.append(
                torch.from_numpy(clips)
                .reshape(len(frame_ids), 1 if single_frame else 2, height, width, 3)
                .permute(0, 1, 4, 2, 3)
                .contiguous()
            )
        return views

    def _load_first_pixel_per_view(
        self,
        episode_index: int,
        pixel_pos: int,
        dino_payloads: Mapping[str, Mapping[str, Any]],
        *,
        raw_frame_id_override: Optional[int] = None,
    ) -> list[torch.Tensor]:
        raw_frame_ids = []
        for key in self.used_video_keys[:1]:
            payload = dino_payloads[key]
            frame_ids = self._payload_frame_ids(payload)
            raw_frame_ids.append(
                int(raw_frame_id_override) if raw_frame_id_override is not None else int(frame_ids[int(pixel_pos)])
            )
        stacked = self._load_pixels_for_frame_ids_per_view(
            episode_index,
            raw_frame_ids,
            dino_payloads,
        )
        return [view[0] for view in stacked]

    def _normalize_and_reorder_action(self, action: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        feature_mask = np.ones_like(action, dtype=bool)
        action_norm = action * self.action_norm_affine_scale + self.action_norm_affine_offset
        if self.action_norm_mode == "z-score" and self.action_zscore_exclude_mask.any():
            action_norm = np.where(self.action_zscore_exclude_mask, action, action_norm)
        action_norm = np.clip(action_norm, -5.0, 5.0)
        return torch.from_numpy(action_norm).float(), torch.from_numpy(feature_mask).bool()

    def _gather_chunk_actions(
        self,
        episode_action: torch.Tensor,
        start_frame: int,
        current_joint_obs: torch.Tensor | None = None,
    ):
        if episode_action.ndim != 2:
            raise ValueError(f"Expected episode_action [T,D], got {tuple(episode_action.shape)}")
        ep_len = int(episode_action.shape[0])
        if ep_len <= 0:
            raise ValueError("Empty action episode encountered")

        action_stride = self._action_temporal_stride()
        desired_ids = start_frame + torch.arange(self.action_horizon, dtype=torch.long) * action_stride
        clamped_ids = torch.clamp(desired_ids, min=0, max=ep_len - 1)
        action_is_pad = (desired_ids != clamped_ids).view(self.future_blocks, self.action_per_frame)
        action = episode_action[clamped_ids].detach().cpu().numpy()
        if self.env_type == "robotwin_tshape" and self.robotwin_action_space == "eef":
            left_action = get_relative_pose(action[:, :7]).numpy()
            right_action = get_relative_pose(action[:, 8:15]).numpy()
            action = np.concatenate([left_action, action[:, 7:8], right_action, action[:, 15:16]], axis=1)
        elif (
            self.env_type == "robotwin_tshape"
            and self.robotwin_action_space == "joint"
            and self.robotwin_qpos_action_mode == "rel_qpos"
        ):
            if current_joint_obs is None:
                raise ValueError("rel_qpos action mode requires current observation.state for tick0 qpos.")
            base_qpos = current_joint_obs.detach().cpu().numpy().astype(action.dtype, copy=False).reshape(-1)
            if base_qpos.shape[0] != action.shape[-1]:
                raise ValueError(
                    "rel_qpos base qpos dim mismatch: "
                    f"base_dim={base_qpos.shape[0]}, action_dim={action.shape[-1]}"
                )
            action = action - base_qpos[None, :]

        if action.shape[-1] != self.delta_action_dim_mask.shape[0]:
            raise ValueError(
                "Action dim mismatch after transform: "
                f"action_dim={action.shape[-1]}, delta_action_dim_mask={self.delta_action_dim_mask.shape[0]}"
            )
        if action_is_pad.any():
            flat_pad = action_is_pad.reshape(-1).detach().cpu().numpy().astype(bool)
            action[flat_pad[:, None] & self.delta_action_dim_mask[None, :]] = 0.0

        action_norm, feature_mask = self._normalize_and_reorder_action(action)
        action_norm = action_norm.view(self.future_blocks, self.action_per_frame, -1).permute(2, 0, 1).unsqueeze(-1).contiguous()
        feature_mask = feature_mask.view(self.future_blocks, self.action_per_frame, -1).permute(2, 0, 1).unsqueeze(-1).contiguous()
        pad_mask_4d = (~action_is_pad).unsqueeze(0).unsqueeze(-1)
        actions_mask = feature_mask & pad_mask_4d
        return action_norm, actions_mask, action_is_pad.contiguous()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        idx = idx % len(self.samples)
        sample_meta = self.samples[idx]
        episode_index = int(sample_meta["episode_index"])
        episode_length = int(sample_meta["episode_length"])
        tasks = sample_meta.get("tasks", [])
        start_frame = None
        try:
            if self.sample_index_mode == "frame":
                start_frame = int(sample_meta["start_frame"])
            else:
                min_start = 0
                max_start = max(min_start, episode_length - 1)
                start_stride = self._action_temporal_stride()
                if max_start > min_start:
                    max_step = (max_start - min_start) // start_stride
                    start_frame = min_start + start_stride * int(torch.randint(0, max_step + 1, (1,)).item())
                else:
                    start_frame = min_start

            if self.online_vjepa:
                # Full-rate selfpair caches contain every source frame in order.
                # Derive the same indices from episode length without reading latents.
                frame_ids = torch.arange(episode_length)
                metadata = {"encode_mode": "single_frame"} if self.online_vjepa_single_frame else None
                pos = self._resolve_chunk_positions(frame_ids, start_frame, teacher_payload=metadata)
                current_sample_frame = int(pos["pixel_pos"])
                current_frame_id = frame_ids[current_sample_frame]
                teacher_positions = pos["teacher_pos"]
                teacher_frame_ids = frame_ids[teacher_positions]
                online_vjepa_pixels = self._load_online_vjepa_pixels(
                    episode_index, [int(current_frame_id), *teacher_frame_ids.tolist()]
                )
                input_pixels = [view[0, -1] for view in online_vjepa_pixels]
                teacher_dim = int(_cfg_require(self.config, "teacher_dim"))
                anchor = torch.empty(0, teacher_dim, dtype=torch.bfloat16)
                future = torch.empty(teacher_positions.numel(), 0, teacher_dim, dtype=torch.bfloat16)
                teacher_parts = {
                    "anchor_dino_cls": anchor,
                    "anchor_dino_registers": anchor,
                    "anchor_dino_spatial": anchor,
                    "dino_cls": future,
                    "dino_spatial": future,
                }
                teacher_view_oob = torch.zeros_like(teacher_positions, dtype=torch.bool)
                future_input_pixels = None
            else:
                online_vjepa_pixels = None
                if self.teacher_type == "vjepa":
                    teacher_payloads = self._load_vjepa_episode(episode_index)
                else:
                    teacher_payloads = self._load_dino_episode(episode_index)
                frame_ids = self._payload_frame_ids(teacher_payloads[self.used_video_keys[0]])
                pos = self._resolve_chunk_positions(
                    frame_ids,
                    start_frame,
                    teacher_payload=teacher_payloads[self.used_video_keys[0]],
                )
                current_sample_frame = (
                    start_frame if self.teacher_type == "vjepa" and self.use_runtime_current_vjepa_anchor
                    else int(pos["pixel_pos"])
                )
                current_frame_id = (
                    torch.tensor(start_frame, dtype=torch.long)
                    if self.teacher_type == "vjepa" and self.use_runtime_current_vjepa_anchor
                    else frame_ids[pos["pixel_pos"]].clone().to(dtype=torch.long)
                )
                input_pixels = self._load_first_pixel_per_view(
                    episode_index,
                    int(pos["pixel_pos"]),
                    teacher_payloads,
                    raw_frame_id_override=(start_frame if self.teacher_type == "vjepa" and self.use_runtime_current_vjepa_anchor else None),
                )
                teacher_positions = pos["teacher_pos"] if self.enable_future_loss else pos["teacher_pos"][:0]
                if self.teacher_type == "vjepa":
                    teacher_parts, teacher_view_oob = self._merge_vjepa_across_views(
                        teacher_payloads,
                        current_position=pos["pixel_pos"].view(1),
                        teacher_positions=teacher_positions,
                    )
                else:
                    teacher_parts, teacher_view_oob = self._merge_dino_across_views(
                        teacher_payloads,
                        current_position=pos["pixel_pos"].view(1),
                        teacher_positions=teacher_positions,
                    )
                if self.teacher_type == "vjepa":
                    teacher_frame_ids = self._payload_teacher_frame_ids(
                        teacher_payloads[self.used_video_keys[0]]
                    )[teacher_positions].contiguous()
                else:
                    teacher_frame_ids = frame_ids[teacher_positions].contiguous()
                future_input_pixels = None
                if self.enable_future_loss and self.use_runtime_future_vjepa_teacher and teacher_frame_ids.numel() > 0:
                    future_input_pixels = self._load_pixels_for_frame_ids_per_view(
                        episode_index,
                        [int(v) for v in teacher_frame_ids.tolist()],
                        teacher_payloads,
                    )
            teacher_is_pad_raw = pos["teacher_is_pad"].contiguous()
            if teacher_view_oob.numel() > 0:
                teacher_is_pad_raw = teacher_is_pad_raw | teacher_view_oob.to(dtype=torch.bool)
            if not self.enable_future_loss:
                teacher_is_pad = teacher_is_pad_raw[:0].contiguous()
                teacher_frame_offsets = None
            elif self.defer_future_pool_to_model:
                teacher_is_pad = teacher_is_pad_raw
                teacher_frame_offsets = pos["teacher_frame_offsets_raw"]
                if teacher_frame_offsets is not None:
                    teacher_frame_offsets = teacher_frame_offsets.contiguous()
            else:
                teacher_parts, teacher_is_pad, teacher_frame_ids, teacher_frame_offsets = (
                    self._pool_future_teacher_outputs(
                        teacher_parts,
                        teacher_is_pad_raw,
                        teacher_frame_ids,
                        pos["teacher_frame_offsets_raw"],
                    )
                )

            ep_start, ep_end = self._episode_global_bounds(episode_index)
            batch = self._hf_action_view[ep_start:ep_end]
            episode_action = batch["action"]
            if not torch.is_tensor(episode_action):
                episode_action = torch.as_tensor(episode_action)
            proprio = None
            episode_state = None
            action_realign_applied = False
            action_realign_ratio = 0.0
            if self._has_proprio:
                state_batch = self._hf_state_view[ep_start:ep_end]
                episode_state = state_batch["observation.state"]
                if not torch.is_tensor(episode_state):
                    episode_state = torch.as_tensor(episode_state)
                episode_action = self._maybe_realign_absolute_actions(
                    episode_index,
                    episode_action,
                    episode_state,
                )
                action_realign_applied = self._absolute_action_realign_dataset
                action_realign_ratio = self._absolute_action_realign_same_frame_ratio
                proprio_frame = (
                    start_frame
                    if self.env_type == "robotwin_tshape" and self.robotwin_action_space == "joint"
                    else current_sample_frame
                )
                proprio = episode_state[proprio_frame].float()  # [proprio_dim]
                proprio = self._normalize_proprio(proprio)
            current_joint_obs = None
            if (
                self.env_type == "robotwin_tshape"
                and self.robotwin_action_space == "joint"
                and self.robotwin_qpos_action_mode == "rel_qpos"
            ):
                if episode_state is None:
                    raise ValueError("rel_qpos action mode requires observation.state in the dataset.")
                current_joint_obs = episode_state[start_frame].float()
            actions, actions_mask, action_is_pad = self._gather_chunk_actions(
                episode_action,
                start_frame,
                current_joint_obs=current_joint_obs,
            )

            out = {
                "episode_index": episode_index,
                "tasks": tasks,
                "prompt": tasks[0] if isinstance(tasks, (list, tuple)) and len(tasks) > 0 else None,
                "episode_length": torch.tensor(episode_length, dtype=torch.long),
                "start_frame": torch.tensor(start_frame, dtype=torch.long),
                "end_frame": torch.tensor(episode_length, dtype=torch.long),
                "input_pixels": input_pixels,
                "pixel_frame_id": current_frame_id,
                "image_frame_ids": torch.cat([current_frame_id.view(1), teacher_frame_ids], dim=0).contiguous(),
                "image_is_pad": torch.cat([pos["image_is_pad"][:1], teacher_is_pad], dim=0).contiguous(),
                "teacher_is_pad": teacher_is_pad.contiguous(),
                "actions": actions,
                "actions_mask": actions_mask,
                "action_is_pad": action_is_pad,
                "action_realign_applied": torch.tensor(action_realign_applied, dtype=torch.bool),
                "action_realign_same_frame_ratio": torch.tensor(action_realign_ratio, dtype=torch.float32),
                "teacher_frame_ids": teacher_frame_ids,
                "num_steps": torch.tensor(self.semantic_future_blocks if self.enable_future_loss else 0, dtype=torch.long),
                **({"teacher_frame_offsets": teacher_frame_offsets} if teacher_frame_offsets is not None else {}),
                **teacher_parts,
            }
            if online_vjepa_pixels is not None:
                out["online_vjepa_pixels"] = online_vjepa_pixels
            if future_input_pixels is not None:
                out["future_input_pixels"] = future_input_pixels
            if proprio is not None:
                out["proprio"] = proprio

            if self.return_text_emb:
                task_text = tasks[0] if isinstance(tasks, (list, tuple)) and len(tasks) > 0 else ""
                text_emb = self._load_text_emb_for_task(task_text)
                if text_emb is not None:
                    out["text_emb"] = text_emb
            if self.return_latents:
                # Latent span files are keyed by the full episode boundary.
                latent_payloads = self._maybe_load_latent_span(episode_index, 0, episode_length)
                if latent_payloads is not None:
                    out["latent_payloads"] = latent_payloads
            return out
        except Exception as exc:
            raise RuntimeError(
                "SemanticChunkLeRobotDataset sample failed: "
                f"repo_id={self.repo_id} root={self.root} idx={idx} "
                f"episode_index={episode_index} episode_length={episode_length} "
                f"start_frame={start_frame} teacher_type={self.teacher_type} "
                f"views={self.used_video_keys}"
            ) from exc

    def __len__(self) -> int:
        return len(self.samples)


class MultiSemanticChunkLeRobotDataset(torch.utils.data.Dataset):
    def __init__(self, config: Any):
        dataset_path = str(_cfg_require(config, "dataset_path"))
        num_init_worker = int(_cfg_require(config, "num_init_worker"))
        repo_list = recursive_find_file(dataset_path, "info.json")
        repo_list = sorted({str(Path(v).parent.parent) for v in repo_list})
        repo_list = _filter_repo_list_by_variant(repo_list, _cfg_get(config, "dataset_variant"))
        repo_list = _filter_repo_list(repo_list, _cfg_get(config, "dataset_repo_allowlist"))
        requested_tasks = _normalize_task_filters(_cfg_get(config, "task_allowlist"))
        if requested_tasks and _robotwin_task_filter_uses_repo_names(config):
            repo_list = _filter_repo_list(repo_list, requested_tasks)
        if len(repo_list) == 0:
            raise ValueError(f"No LeRobot dataset found under {dataset_path}. Expected */meta/info.json")
        self.repo_roots = tuple(repo_list)
        self.repo_list = tuple(_repo_display_name(repo, config) for repo in repo_list)
        construct_func = partial(SemanticChunkLeRobotDataset, config=config)
        if num_init_worker > 1:
            with Pool(num_init_worker) as pool:
                self._datasets = pool.map(construct_func, repo_list)
        else:
            self._datasets = [construct_func(repo_id) for repo_id in repo_list]
        self.item_id_to_dataset_id, self.acc_dset_num = self._get_item_id_to_dataset_id()
        if len(self) == 0:
            if requested_tasks:
                raise ValueError(
                    "Task-level filtering removed every training sample. "
                    f"Requested tasks={list(requested_tasks)} repos={list(self.repo_list)}"
                )

    def _get_item_id_to_dataset_id(self):
        item_id_to_dataset_id = {}
        acc_dset_num = {}
        acc_nums = [0]
        running = 0
        for dset_id, dset in enumerate(self._datasets):
            acc_nums.append(acc_nums[-1] + len(dset))
            for _ in range(len(dset)):
                item_id_to_dataset_id[running] = dset_id
                running += 1
        for did in range(len(self._datasets)):
            acc_dset_num[did] = acc_nums[did]
        return item_id_to_dataset_id, acc_dset_num

    def __len__(self):
        return sum(len(v) for v in self._datasets)

    def __getitem__(self, idx: int):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds for merged dataset of size {len(self)}")
        dset_id = self.item_id_to_dataset_id[idx]
        local_idx = idx - self.acc_dset_num[dset_id]
        try:
            return self._datasets[dset_id][local_idx]
        except Exception as exc:
            repo_id = getattr(self._datasets[dset_id], "repo_id", "<unknown>")
            raise RuntimeError(
                "MultiSemanticChunkLeRobotDataset fetch failed: "
                f"global_idx={idx} local_idx={local_idx} dset_id={dset_id} repo_id={repo_id}"
            ) from exc


class ResumableEpochSampler(Sampler[int]):
    def __init__(self, dataset, seed: int, batch_size: int, num_processes: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + self.epoch + self.epoch_offset)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()
        if self.epoch == 0 and self.resume_batch_offset > 0:
            sample_offset = self.resume_batch_offset * self.batch_size * self.num_processes
            indices = indices[sample_offset:]
        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)
