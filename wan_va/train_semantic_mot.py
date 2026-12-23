import argparse
import datetime
import faulthandler
import inspect
import json
import math
import os
import re
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import copy
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
try:
    from torch.distributed.optim import ZeroRedundancyOptimizer
except Exception:
    ZeroRedundancyOptimizer = None
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

try:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import (
        CPUOffload,
        FullStateDictConfig,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    try:
        from torch.distributed.fsdp.wrap import (
            size_based_auto_wrap_policy,
            transformer_auto_wrap_policy,
        )
    except Exception:
        size_based_auto_wrap_policy = None
        transformer_auto_wrap_policy = None
    _HAS_FSDP = True
except Exception:
    FSDP = None
    CPUOffload = None
    FullStateDictConfig = None
    ShardingStrategy = None
    StateDictType = None
    MixedPrecision = None
    size_based_auto_wrap_policy = None
    transformer_auto_wrap_policy = None
    _HAS_FSDP = False

try:
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        set_model_state_dict,
        set_optimizer_state_dict,
        StateDictOptions,
    )
    _HAS_STATE_DICT_API = True
except Exception:
    get_model_state_dict = None
    set_model_state_dict = None
    set_optimizer_state_dict = None
    StateDictOptions = None
    _HAS_STATE_DICT_API = False

from tools.swanlab_metrics import track_training
from copper_config import prepare_training_norm
from wan_va.configs import VA_CONFIGS
from wan_va.dataset.lerobot_ours_dataset import MultiSemanticChunkLeRobotDataset
from wan_va.distributed.ddp_config import configure_model_ddp
from wan_va.distributed.semantic_fsdp2 import apply_semantic_ac, shard_semantic_model
from wan_va.modules.semantic_mot_blocks import ExpertBlock
from wan_va.modules.semantic_mot_utils import (
    build_semantic_mot_model,
    load_semantic_mot_checkpoint,
    maybe_dump_model_summary,
    save_semantic_mot_checkpoint,
)


def debug_specific_gradients(model: nn.Module, idx_list: list):
    """Report gradients after backward, indexing only trainable parameters."""
    print(f"\nGradients for trainable parameter indices {idx_list}")

    trainable_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

    for i, (name, param) in enumerate(trainable_params):
        if i in idx_list:
            shape_str = str(list(param.shape))

            if param.grad is None:
                grad_status = "grad=None"
            elif torch.all(param.grad == 0):
                grad_status = "grad=0"
            else:
                grad_norm = param.grad.norm().item()
                grad_status = f"grad_norm={grad_norm:.6f}"

            print(f"Idx {i:<3} | [{name:30s}] shape={shape_str:20s} | {grad_status}")
    print("-" * 65)




def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _cfg_require(cfg: Any, key: str) -> Any:
    value = _cfg_get(cfg, key)
    if value is None:
        raise KeyError(f"Missing required config key: {key}")
    return value


def _resolve_schedule_anneal(
    start_value: float,
    end_value: float,
    progress: float,
    anneal_type: str,
) -> float:
    progress = min(max(float(progress), 0.0), 1.0)
    if anneal_type == "linear":
        weight = progress
    elif anneal_type == "cosine":
        weight = 0.5 * (1.0 - math.cos(math.pi * progress))
    else:
        raise ValueError(
            f"Unsupported anneal_type={anneal_type!r}; expected 'linear' or 'cosine'."
        )
    return float(start_value + (end_value - start_value) * weight)


def _collect_checkpoint_config_overrides(cfg: Any) -> Dict[str, Any]:
    keys = (
        "dataset_path",
        "dataset_variant",
        "dataset_repo_allowlist",
        "action_norm_mode",
        "norm_stat",
        "action_zscore_exclude_dims",
        "teacher_latent_norm_enabled",
        "robotwin_action_space",
        "robotwin_action_type",
        "robotwin_qpos_action_mode",
        "proprio_norm_mode",
        "proprio_norm_stat",
        "proprio_norm_clip",
        "proprio_zscore_exclude_dims",
        "use_proprio",
        "proprio_dim",
        "checkpoint_normalization",
    )
    overrides: Dict[str, Any] = {}
    for key in keys:
        value = _cfg_get(cfg, key)
        if value is not None:
            overrides[key] = value
    return overrides


def _normalization_values_equal(reference: Any, value: Any) -> bool:
    """Compare dataset-derived normalization tensors without dtype noise."""
    return bool(np.allclose(np.asarray(reference), np.asarray(value), rtol=0.0, atol=1e-8))


def _collect_checkpoint_normalization(dataset: Any, cfg: Any) -> Dict[str, Any]:
    """Capture the exact normalization values used by the training dataset.

    Dataset configs intentionally allow empty stats and resolve them from the
    training data root.  That is convenient for training, but deployment must
    never need that root.  Store the resolved values in every checkpoint.
    """
    child_datasets = tuple(getattr(dataset, "_datasets", ()))
    if not child_datasets:
        raise ValueError("Cannot capture checkpoint normalization from an empty training dataset.")

    first = child_datasets[0]
    action = {
        "mode": str(first.action_norm_mode),
        "center": np.asarray(first.action_norm_center, dtype=np.float32).reshape(-1).tolist(),
        "scale": np.asarray(first.action_norm_scale, dtype=np.float32).reshape(-1).tolist(),
        "zscore_exclude_dims": [int(v) for v in np.flatnonzero(first.action_zscore_exclude_mask)],
    }
    for child in child_datasets[1:]:
        if (
            str(child.action_norm_mode) != action["mode"]
            or not _normalization_values_equal(first.action_norm_center, child.action_norm_center)
            or not _normalization_values_equal(first.action_norm_scale, child.action_norm_scale)
            or not np.array_equal(first.action_zscore_exclude_mask, child.action_zscore_exclude_mask)
        ):
            raise ValueError(
                "Selected datasets resolve to different action normalization statistics. "
                "A single policy checkpoint requires one shared action normalization."
            )

    proprio = None
    first_proprio = getattr(first, "_proprio_norm", None)
    if first_proprio is not None:
        proprio = {
            "mode": str(first_proprio["mode"]),
            "center": first_proprio["center"].detach().cpu().float().reshape(-1).tolist(),
            "scale": first_proprio["scale"].detach().cpu().float().reshape(-1).tolist(),
            "clip": float(getattr(first, "proprio_norm_clip", 5.0)),
            "zscore_exclude_dims": [int(v) for v in getattr(first, "proprio_zscore_exclude_dims", ())],
        }
        for child in child_datasets[1:]:
            child_proprio = getattr(child, "_proprio_norm", None)
            if (
                child_proprio is None
                or str(child_proprio["mode"]) != proprio["mode"]
                or not _normalization_values_equal(first_proprio["center"], child_proprio["center"])
                or not _normalization_values_equal(first_proprio["scale"], child_proprio["scale"])
                or tuple(getattr(child, "proprio_zscore_exclude_dims", ()))
                != tuple(getattr(first, "proprio_zscore_exclude_dims", ()))
            ):
                raise ValueError(
                    "Selected datasets resolve to different proprio normalization statistics. "
                    "A single policy checkpoint requires one shared proprio normalization."
                )

    dino_mean = _cfg_get(cfg, "dino_spatial_mean")
    return {
        "version": 1,
        "action": action,
        "proprio": proprio,
        "dino_spatial": {
            "enabled": bool(_cfg_get(cfg, "teacher_latent_norm_enabled") is not False),
            "mean": None if dino_mean is None else [float(v) for v in dino_mean],
            "global_scale": float(_cfg_get(cfg, "dino_spatial_global_scale") or 1.0),
        },
        "pixel": {
            "normalize_to_neg1_pos1": bool(_cfg_get(cfg, "pixel_normalize_to_neg1_pos1")),
        },
    }


def _set_cfg(cfg: Any, key: str, value: Any) -> None:
    if isinstance(cfg, dict):
        cfg[key] = value
    else:
        setattr(cfg, key, value)


def _parse_cli_list(value: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if value is None:
        return None
    raw_items = [value] if isinstance(value, str) else list(value)
    tokens: list[str] = []
    for item in raw_items:
        for token in str(item).split(","):
            token = token.strip()
            if token:
                tokens.append(token)
    return tokens or None


def _slugify_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    token = re.sub(r"_+", "_", token).strip("._-")
    return token or "run"


def build_default_run_name(cfg: Any) -> str:
    config_key = _cfg_get(cfg, "config_key")
    if config_key:
        name_tokens = [_slugify_token(config_key)]
    else:
        cfg_label = getattr(cfg, "__name__", "run")
        name_tokens = [_slugify_token(cfg_label)]

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name_tokens.append(timestamp)
    return "_".join(name_tokens)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_compact_training_cfg(cfg: Any) -> None:
    if not bool(_cfg_get(cfg, "compact_latent_enabled") or False):
        raise ValueError(
            "Legacy dense/cls semantic training has been removed from the active training path. "
            "Set compact_latent_enabled=True and train via the compact model only."
        )


def _resolve_enable_future_loss(cfg: Any) -> bool:
    value = _cfg_get(cfg, "enable_future_loss")
    if value is None:
        value = _cfg_get(cfg, "enable_compact_future")
    return bool(value is not False)


def resolve_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    s = str(value).lower()
    if s in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if s in {"fp16", "float16", "half", "torch.float16"}:
        return torch.float16
    if s in {"fp32", "float32", "torch.float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype spec: {value}")


def resolve_reduce_dtype(value: Any) -> torch.dtype:
    if value is None:
        return torch.float32
    return resolve_dtype(value)


def resolve_fsdp_sharding(value: Any):
    if ShardingStrategy is None:
        return None
    if value is None:
        return ShardingStrategy.FULL_SHARD
    s = str(value).strip().lower()
    mapping = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    if s not in mapping:
        raise ValueError(
            f"Unsupported fsdp_sharding_strategy={value!r}. "
            "Use one of: full_shard, shard_grad_op, no_shard."
        )
    return mapping[s]


def init_logger(rank: int):
    import logging
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("semantic_mot_train")


def init_distributed() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def dist_mean_scalar(x: torch.Tensor) -> float:
    if not dist.is_initialized():
        return float(x.detach().item())
    y = x.detach().clone()
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    y /= dist.get_world_size()
    return float(y.item())


def move_to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def training_batch_to_device(
    batch: Dict[str, Any],
    device: torch.device,
    require_text_emb: bool,
    model_dtype: torch.dtype,
    keep_dino_spatial_on_cpu: bool = False,
) -> Dict[str, Any]:
    dino_keys = {
        "anchor_dino_cls",
        "anchor_dino_registers",
        "anchor_dino_spatial",
        "dino_cls",
        "dino_spatial",
    }
    keys = [
        "input_pixels",
        "future_input_pixels",
        "anchor_dino_cls",
        "anchor_dino_registers",
        "anchor_dino_spatial",
        "dino_cls",
        "dino_spatial",
        "actions",
        "actions_mask",
        "action_is_pad",
        "action_realign_applied",
        "action_realign_same_frame_ratio",
        "teacher_is_pad",
        "teacher_frame_offsets",
    ]
    if require_text_emb:
        keys.append("text_emb")
    if "proprio" in batch:
        keys.append("proprio")
    out = {}
    for key in keys:
        if key not in batch:
            continue
        if key == "dino_spatial" and keep_dino_spatial_on_cpu:
            out[key] = batch[key]
        elif key in {"input_pixels", "future_input_pixels"}:
            out[key] = [
                (view.to(device=device, non_blocking=True).float() / 255.0) * 2.0 - 1.0
                if view.dtype == torch.uint8 else view.to(device=device, non_blocking=True)
                for view in batch[key]
            ]
        elif key in dino_keys:
            out[key] = batch[key].to(device=device, dtype=model_dtype, non_blocking=True)
        else:
            out[key] = move_to_device(batch[key], device)
    return out

def _resolve_text_emb_max_tokens(cfg: Any) -> int:
    raw_value = _cfg_get(cfg, "text_emb_max_tokens", 64)
    max_tokens = 64 if raw_value is None else int(raw_value)
    if max_tokens == 0 or max_tokens < -1:
        raise ValueError(f"text_emb_max_tokens must be -1 or a positive integer, got {max_tokens}")
    return max_tokens


def _resolve_text_emb_use_padding_mask(cfg: Any) -> bool:
    raw_value = _cfg_get(cfg, "text_emb_use_padding_mask", True)
    return True if raw_value is None else bool(raw_value)


def build_context(batch: Dict[str, torch.Tensor], cfg: Any):
    text_emb = batch.get("text_emb", None)
    if text_emb is None:
        return None, None
    if text_emb.ndim == 2:
        text_emb = text_emb.unsqueeze(0)
    if text_emb.ndim != 3:
        raise ValueError(f"text_emb must be [B,L,D] or [L,D], got {tuple(text_emb.shape)}")
    max_tokens = _resolve_text_emb_max_tokens(cfg)
    if max_tokens > 0:
        text_emb = text_emb[:, :max_tokens]
    text_emb = text_emb.contiguous()
    if _resolve_text_emb_use_padding_mask(cfg):
        context_mask = text_emb.abs().sum(dim=-1).gt(0)
    else:
        context_mask = torch.ones(text_emb.shape[:2], device=text_emb.device, dtype=torch.bool)
    return text_emb, context_mask


def semantic_chunk_collate_fn(batch: list[dict]) -> dict:
    if not batch:
        raise ValueError("Empty batch")
    num_views = len(batch[0]["input_pixels"])
    collated_pixels = [torch.stack([x["input_pixels"][v] for x in batch], dim=0) for v in range(num_views)]
    collated = {
        "input_pixels": collated_pixels,
        "anchor_dino_cls": torch.stack([x["anchor_dino_cls"] for x in batch], dim=0),
        "anchor_dino_registers": torch.stack([x["anchor_dino_registers"] for x in batch], dim=0),
        "anchor_dino_spatial": torch.stack([x["anchor_dino_spatial"] for x in batch], dim=0),
        "dino_cls": torch.stack([x["dino_cls"] for x in batch], dim=0),
        "dino_spatial": torch.stack([x["dino_spatial"] for x in batch], dim=0),
        "actions": torch.stack([x["actions"] for x in batch], dim=0),
        "actions_mask": torch.stack([x["actions_mask"] for x in batch], dim=0),
        "action_is_pad": torch.stack([x["action_is_pad"] for x in batch], dim=0),
        "teacher_is_pad": torch.stack([x["teacher_is_pad"] for x in batch], dim=0),
        "image_is_pad": torch.stack([x["image_is_pad"] for x in batch], dim=0),
        "teacher_frame_ids": torch.stack([x["teacher_frame_ids"] for x in batch], dim=0),
        "pixel_frame_id": torch.stack([x["pixel_frame_id"] for x in batch], dim=0),
        "start_frame": torch.stack([x["start_frame"] for x in batch], dim=0),
        "end_frame": torch.stack([x["end_frame"] for x in batch], dim=0),
        "num_steps": torch.stack([x["num_steps"] for x in batch], dim=0),
        "episode_index": torch.tensor([int(x["episode_index"]) for x in batch], dtype=torch.long),
        "prompt": [x.get("prompt", None) for x in batch],
    }
    if "online_vjepa_pixels" in batch[0]:
        collated["online_vjepa_pixels"] = [
            torch.stack([sample["online_vjepa_pixels"][view] for sample in batch])
            for view in range(num_views)
        ]
    has_future_pixels = [("future_input_pixels" in x and isinstance(x["future_input_pixels"], (list, tuple))) for x in batch]
    if any(has_future_pixels) and not all(has_future_pixels):
        raise RuntimeError("Inconsistent future_input_pixels presence inside a batch.")
    if all(has_future_pixels):
        num_future_views = len(batch[0]["future_input_pixels"])
        collated["future_input_pixels"] = [
            torch.stack([x["future_input_pixels"][v] for x in batch], dim=0)
            for v in range(num_future_views)
        ]
    has_text = [("text_emb" in x and torch.is_tensor(x["text_emb"])) for x in batch]
    if any(has_text) and not all(has_text):
        raise RuntimeError(
            "Inconsistent text_emb presence inside a batch. "
            "Some samples have text_emb while others do not."
        )
    if all(has_text):
        collated["text_emb"] = torch.stack([x["text_emb"] for x in batch], dim=0)
    has_proprio = [("proprio" in x and torch.is_tensor(x["proprio"])) for x in batch]
    if all(has_proprio):
        collated["proprio"] = torch.stack([x["proprio"] for x in batch], dim=0)
    has_offsets = [("teacher_frame_offsets" in x and x["teacher_frame_offsets"] is not None) for x in batch]
    if all(has_offsets):
        collated["teacher_frame_offsets"] = torch.stack([x["teacher_frame_offsets"] for x in batch], dim=0)
    return collated


class Trainer:
    def _archive_existing_run_artifacts(self) -> Optional[Path]:
        """Move artifacts from an earlier run aside before reusing its run name."""
        existing = [path for path in self.save_root.iterdir() if path.name != "archived_runs"]
        if not existing:
            return None

        archive_root = self.save_root / "archived_runs"
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_dir = archive_root / timestamp
        suffix = 1
        while archive_dir.exists():
            archive_dir = archive_root / f"{timestamp}_{suffix}"
            suffix += 1
        archive_dir.mkdir(parents=True)
        for path in existing:
            path.replace(archive_dir / path.name)
        return archive_dir

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.rank, self.local_rank, self.world_size = init_distributed()
        _set_cfg(self.cfg, "rank", self.rank)
        _set_cfg(self.cfg, "local_rank", self.local_rank)
        _set_cfg(self.cfg, "world_size", self.world_size)

        self.logger = init_logger(self.rank)
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        self.dtype = resolve_dtype(_cfg_require(cfg, "param_dtype"))
        self.distributed_backend = str(_cfg_require(cfg, "distributed_backend")).lower()
        if self.distributed_backend not in {"ddp", "fsdp", "fsdp2"}:
            raise ValueError(
                f"Unsupported distributed_backend={self.distributed_backend!r}. "
                "Use one of: ddp, fsdp, fsdp2."
            )
        self.gradient_accumulation_steps = int(_cfg_require(cfg, "gradient_accumulation_steps"))
        base_save_root = Path(_cfg_require(cfg, "save_root"))
        run_name = _cfg_get(cfg, "run_name")
        if not run_name:
            run_name = build_default_run_name(cfg)
        self.run_name = run_name
        self.save_root = base_save_root / run_name
        self.save_root.mkdir(parents=True, exist_ok=True)
        archived_run_dir = None
        if self.rank == 0:
            archived_run_dir = self._archive_existing_run_artifacts()
        if dist.is_initialized():
            dist.barrier()
        self.checkpoint_root = self.save_root / "checkpoints"
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.checkpoint_keep_last_n = max(int(_cfg_get(cfg, "checkpoint_keep_last_n", 0) or 0), 0)
        self.step = 0
        self.run_info_path = self.save_root / "run_info.json"
        self.latest_checkpoint_path = self.save_root / "latest_checkpoint.json"
        self.best_checkpoint_info_path = self.save_root / "best_checkpoint.json"
        self.best_action_checkpoint_info_path = self.save_root / "best_action_checkpoint.json"
        self._probe_watchdog_thread = None
        self._probe_watchdog_stop = threading.Event()
        self._probe_last_stage = "init"
        self._probe_last_time = time.monotonic()
        self._probe_dumped_stage_key = None
        self.debug_probe_enabled = bool(_cfg_get(cfg, "debug_probe_enabled", False))
        self.debug_probe_interval = max(int(_cfg_get(cfg, "debug_probe_interval", 1) or 1), 1)
        self.debug_probe_rank0_only = bool(_cfg_get(cfg, "debug_probe_rank0_only", False))
        self.debug_probe_timeout_sec = float(_cfg_get(cfg, "debug_probe_timeout_sec", 0.0) or 0.0)
        self.debug_probe_log_path = self.save_root / f"probe_rank{self.rank}.log"
        self._init_probe_debugging()

        if self.rank == 0:
            if archived_run_dir is not None:
                self.logger.info("Archived artifacts from previous run to %s", archived_run_dir)
            self.logger.info("Run directory: %s", self.save_root)
            self.logger.info(
                "Re-eval shortcut: RUN_DIR=%s STEP=auto bash run_eval.sh",
                self.save_root,
            )

        self.logger.info("Building dataset ...")
        train_data_cfg = copy.deepcopy(self.cfg)
        _set_cfg(train_data_cfg, "is_training_set", True)
        self.train_dataset = MultiSemanticChunkLeRobotDataset(config=train_data_cfg)
        # Resolve dataset-backed stats once during training and make them part
        # of each checkpoint.  Deployment then has no dependency on the
        # original LeRobot root or its global_stats.json.
        _set_cfg(
            self.cfg,
            "checkpoint_normalization",
            _collect_checkpoint_normalization(self.train_dataset, self.cfg),
        )
        self.val_eval_interval = max(int(_cfg_get(cfg, "val_eval_interval", 0) or 0), 0)
        self.val_set_proportion = float(_cfg_get(cfg, "val_set_proportion", 0.0) or 0.0)
        self.val_eval_proportion = float(_cfg_get(cfg, "val_eval_proportion", 1.0) or 0.0)
        self.val_num_batches = _cfg_get(cfg, "val_num_batches", None)
        self.val_batch_size = _cfg_get(cfg, "val_batch_size", None)
        if not (0.0 <= self.val_eval_proportion <= 1.0):
            raise ValueError(
                f"val_eval_proportion must be in [0, 1], got {self.val_eval_proportion}"
            )
        if self.val_num_batches is not None:
            self.val_num_batches = int(self.val_num_batches)
            if self.val_num_batches <= 0:
                self.val_num_batches = None
        if self.val_batch_size is None:
            self.val_batch_size = int(_cfg_require(cfg, "batch_size"))
        else:
            self.val_batch_size = int(self.val_batch_size)
        if self.val_batch_size <= 0:
            raise ValueError(f"val_batch_size must be positive, got {self.val_batch_size}")
        self.best_val_checkpoint_enabled = bool(_cfg_get(cfg, "best_val_checkpoint_enabled", False))
        self.best_val_metric = str(_cfg_get(cfg, "best_val_metric", "val/loss") or "val/loss")
        self.best_val_mode = str(_cfg_get(cfg, "best_val_mode", "min") or "min").strip().lower()
        if self.best_val_mode not in {"min", "max"}:
            raise ValueError(f"Unsupported best_val_mode={self.best_val_mode!r}; expected 'min' or 'max'.")
        self.best_val_metric_value: Optional[float] = None
        best_metric_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.best_val_metric).strip("_") or "val_metric"
        self.best_checkpoint_path = self.checkpoint_root / f"best_{best_metric_tag}.pt"
        self.best_action_metric = "val/action"
        self.best_action_metric_value: Optional[float] = None
        self.best_action_checkpoint_path = self.checkpoint_root / "best_val_action.pt"
        self._restore_best_checkpoint_trackers()
        self.val_dataset = None
        if self.val_eval_interval > 0 and self.val_set_proportion >= 1e-6:
            val_data_cfg = copy.deepcopy(self.cfg)
            _set_cfg(val_data_cfg, "is_training_set", False)
            self.val_dataset = MultiSemanticChunkLeRobotDataset(config=val_data_cfg)
            if len(self.val_dataset) == 0:
                self.logger.warning(
                    "Validation split is enabled but produced zero samples; disabling val eval. "
                    "Check val_set_proportion and task filters."
                )
                self.val_dataset = None
        if self.rank == 0 and hasattr(self.train_dataset, "repo_list"):
            selected_repos = list(getattr(self.train_dataset, "repo_list", ()))
            self.logger.info("Training dataset repos (%d): %s", len(selected_repos), selected_repos)
            if self.val_dataset is not None:
                self.logger.info(
                    "Validation split enabled: ratio=%.4f interval=%d train_samples=%d val_samples=%d eval_proportion=%.3f val_batch_size=%d val_num_batches=%s",
                    self.val_set_proportion,
                    self.val_eval_interval,
                    len(self.train_dataset),
                    len(self.val_dataset),
                    self.val_eval_proportion,
                    self.val_batch_size,
                    "full" if self.val_num_batches is None else str(self.val_num_batches),
                )
        sampler = None
        shuffle = self.world_size == 1
        if self.world_size > 1:
            sampler = DistributedSampler(self.train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True, drop_last=False)
            shuffle = False
        load_worker = int(_cfg_require(cfg, "load_worker"))
        prefetch_factor = _cfg_get(cfg, "dataloader_prefetch_factor", 4)
        pin_memory = _cfg_get(cfg, "dataloader_pin_memory", torch.cuda.is_available())
        persistent_workers = _cfg_get(cfg, "dataloader_persistent_workers", load_worker > 0)
        dataloader_timeout = float(_cfg_get(cfg, "dataloader_timeout", 0.0) or 0.0)
        if load_worker <= 0:
            prefetch_factor = None
            persistent_workers = False
            dataloader_timeout = 0.0
        else:
            prefetch_factor = int(prefetch_factor)
            if prefetch_factor <= 0:
                raise ValueError(f"dataloader_prefetch_factor must be positive when load_worker>0, got {prefetch_factor}")
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=int(_cfg_require(cfg, "batch_size")),
            shuffle=shuffle,
            sampler=sampler,
            num_workers=load_worker,
            pin_memory=bool(pin_memory),
            collate_fn=semantic_chunk_collate_fn,
            drop_last=False,
            persistent_workers=bool(persistent_workers),
            prefetch_factor=prefetch_factor,
            timeout=dataloader_timeout,
        )

        self.logger.info("Building semantic MoT model ...")
        self.model, self.model_cfg = build_semantic_mot_model(self.cfg, device=None, dtype=None)

        # With future loss disabled, these parameters are structurally unused:
        # the post-K/V path of the last video block, plus the compact future heads.
        if not _resolve_enable_future_loss(self.cfg):
            if hasattr(self.model, "mot") and "video" in self.model.mot.experts:
                last_layer_idx = int(self.model.mot.num_layers) - 1
                frozen_prefixes = [
                    f"mot.experts.video.blocks.{last_layer_idx}.self_attn.q",
                    f"mot.experts.video.blocks.{last_layer_idx}.self_attn.norm_q",
                    f"mot.experts.video.blocks.{last_layer_idx}.self_attn.o",
                    f"mot.experts.video.blocks.{last_layer_idx}.cross_attn",
                    f"mot.experts.video.blocks.{last_layer_idx}.ffn",
                    "compact_future_in",
                    "compact_future_head",
                ]
                frozen_count = 0
                frozen_names = []
                for name, param in self.model.named_parameters():
                    if not any(name.startswith(prefix) for prefix in frozen_prefixes):
                        continue
                    if not param.requires_grad:
                        continue
                    print(f"[freeze] Setting requires_grad=False for param: {name} (shape={list(param.shape)})")
                    param.requires_grad = False
                    frozen_count += param.numel()
                    frozen_names.append(name)
                self.logger.info(
                    "Future-loss disabled freeze (last video layer=%d): %d params / %.1fM elements frozen. Names=%s",
                    last_layer_idx,
                    len(frozen_names),
                    frozen_count / 1e6,
                    frozen_names,
                )
            else:
                self.logger.warning("enable_future_loss=False but video expert not found in model")


        if self.rank == 0:
            summary_path = self.save_root / "model_summary.json"
            maybe_dump_model_summary(self.model, summary_path)
            self.logger.info(f"Model summary dumped to {summary_path}")
            self.logger.info(f"Parameter report: {self.model.parameter_report()}")

        if self.distributed_backend == "fsdp":
            if not _HAS_FSDP:
                raise RuntimeError("FSDP requested but torch.distributed.fsdp is unavailable")
            if self.dtype != torch.float32:
                # Keep parameters on CPU before FSDP wrapping to avoid a pre-wrap
                # full-model GPU allocation peak.
                self.model.to(dtype=self.dtype)
            if hasattr(self.model, "apply_precision_policy"):
                self.model.apply_precision_policy()

            wrap_policy = str(_cfg_get(cfg, "fsdp_wrap_policy", "expert_block")).lower()
            auto_wrap = None
            if wrap_policy == "expert_block":
                if transformer_auto_wrap_policy is None:
                    self.logger.warning(
                        "transformer_auto_wrap_policy is unavailable; falling back to no auto-wrap."
                    )
                else:
                    auto_wrap = partial(
                        transformer_auto_wrap_policy,
                        transformer_layer_cls={ExpertBlock},
                    )
            elif wrap_policy == "size_based":
                if size_based_auto_wrap_policy is None:
                    self.logger.warning(
                        "size_based_auto_wrap_policy is unavailable; falling back to no auto-wrap."
                    )
                else:
                    min_params = int(_cfg_get(cfg, "fsdp_min_num_params", 20_000_000))
                    auto_wrap = partial(
                        size_based_auto_wrap_policy,
                        min_num_params=max(min_params, 1),
                    )
            elif wrap_policy != "none":
                raise ValueError(
                    f"Unsupported fsdp_wrap_policy={wrap_policy!r}; "
                    "use one of: expert_block, size_based, none"
                )

            sharding = resolve_fsdp_sharding(_cfg_get(cfg, "fsdp_sharding_strategy", "full_shard"))
            mp = None
            if self.dtype != torch.float32:
                mp = MixedPrecision(param_dtype=self.dtype, reduce_dtype=self.dtype, buffer_dtype=self.dtype)
            cpu_offload = None
            if bool(_cfg_get(cfg, "fsdp_cpu_offload", False)):
                if CPUOffload is None:
                    raise RuntimeError("fsdp_cpu_offload=True but CPUOffload is unavailable in this torch build")
                cpu_offload = CPUOffload(offload_params=True)

            fsdp_ctor_params = set(inspect.signature(FSDP.__init__).parameters.keys())
            fsdp_kwargs = {
                "mixed_precision": mp,
                "device_id": self.device if self.device.type == "cuda" else None,
                "auto_wrap_policy": auto_wrap,
            }
            if "use_orig_params" in fsdp_ctor_params:
                fsdp_kwargs["use_orig_params"] = bool(_cfg_get(cfg, "fsdp_use_orig_params", True))
            if "sync_module_states" in fsdp_ctor_params:
                fsdp_kwargs["sync_module_states"] = bool(_cfg_get(cfg, "fsdp_sync_module_states", False))
            if "limit_all_gathers" in fsdp_ctor_params:
                fsdp_kwargs["limit_all_gathers"] = bool(_cfg_get(cfg, "fsdp_limit_all_gathers", True))
            if sharding is not None:
                fsdp_kwargs["sharding_strategy"] = sharding
            if cpu_offload is not None:
                fsdp_kwargs["cpu_offload"] = cpu_offload
            self.model = FSDP(self.model, **fsdp_kwargs)
            print(
                "Using FSDP "
                f"(wrap_policy={wrap_policy}, sharding={_cfg_get(cfg, 'fsdp_sharding_strategy', 'full_shard')}, "
                f"mixed_precision={self.dtype if self.dtype != torch.float32 else None}, "
                f"use_orig_params={bool(_cfg_get(cfg, 'fsdp_use_orig_params', True))})"
            )
        elif self.distributed_backend == "fsdp2":
            if not torch.distributed.is_available():
                raise RuntimeError("FSDP2 requested but torch.distributed is unavailable")
            if self.world_size <= 1:
                self.logger.warning(
                    "FSDP2 requested with WORLD_SIZE<=1; falling back to local single-process model placement."
                )
                self.model.to(self.device)
                if self.dtype != torch.float32:
                    self.model.to(dtype=self.dtype)
                if hasattr(self.model, "apply_precision_policy"):
                    self.model.apply_precision_policy()
            else:
                if self.dtype != torch.float32:
                    # Match the DDP/FSDP parameter dtype path before sharding so
                    # backend changes do not implicitly change model precision.
                    self.model.to(dtype=self.dtype)
                if hasattr(self.model, "apply_precision_policy"):
                    self.model.apply_precision_policy()
                if bool(_cfg_get(cfg, "fsdp2_apply_ac", False)):
                    apply_semantic_ac(self.model)
                self.model = shard_semantic_model(
                    self.model,
                    param_dtype=self.dtype,
                    reduce_dtype=resolve_reduce_dtype(_cfg_get(cfg, "fsdp2_reduce_dtype", "fp32")),
                    reshard_after_forward=bool(_cfg_get(cfg, "fsdp2_reshard_after_forward", True)),
                )
                print(
                    "Using FSDP2 "
                    f"(reduce_dtype={_cfg_get(cfg, 'fsdp2_reduce_dtype', 'fp32')}, "
                    f"reshard_after_forward={bool(_cfg_get(cfg, 'fsdp2_reshard_after_forward', True))}, "
                    f"apply_ac={bool(_cfg_get(cfg, 'fsdp2_apply_ac', False))})"
                )
        elif self.world_size > 1:
            use_custom_fp32_precision = bool(
                _cfg_get(cfg, "enable_custom_fp32_precision", False)
                or _cfg_get(cfg, "enable_fp32_modules", False)
            )
            if use_custom_fp32_precision:
                print(
                    "Using DDP with custom FP32 precision policy "
                    f"(device_ids={[self.local_rank] if self.device.type == 'cuda' else None}, "
                    f"output_device={self.local_rank if self.device.type == 'cuda' else None})"
                )
                self.model = configure_model_ddp(
                    self.model,
                    param_dtype=self.dtype,
                    device=self.device,
                    device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                    local_rank=self.local_rank if self.device.type == "cuda" else None,
                    ddp_find_unused_parameters=bool(_cfg_require(cfg, "ddp_find_unused_parameters")),
                    ddp_static_graph=bool(_cfg_get(cfg, "ddp_static_graph", False)),
                    broadcast_buffers=False,
                    use_fp32_grad_allreduce=False,
                    fp32_grad_allreduce_modules=getattr(self.model, "_fp32_grad_allreduce_modules", None),
                )
            else:
                self.model.to(self.device)
                if self.dtype != torch.float32:
                    self.model.to(dtype=self.dtype)
                if hasattr(self.model, "apply_precision_policy"):
                    self.model.apply_precision_policy()
                print(
                    "Using official DDP "
                    f"(device_ids={[self.local_rank] if self.device.type == 'cuda' else None}, "
                    f"output_device={self.local_rank if self.device.type == 'cuda' else None})"
                )
                ddp_kwargs = dict(
                    device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                    output_device=self.local_rank if self.device.type == "cuda" else None,
                    broadcast_buffers=False,
                    find_unused_parameters=bool(_cfg_require(cfg, "ddp_find_unused_parameters")),
                    gradient_as_bucket_view=True,
                )
                if bool(_cfg_get(cfg, "ddp_static_graph", False)):
                    try:
                        self.model = DDP(self.model, static_graph=True, **ddp_kwargs)
                    except TypeError:
                        self.model = DDP(self.model, **ddp_kwargs)
                        if hasattr(self.model, "_set_static_graph"):
                            self.model._set_static_graph()
                else:
                    self.model = DDP(self.model, **ddp_kwargs)
        else:
            self.model.to(self.device)
            if self.dtype != torch.float32:
                self.model.to(dtype=self.dtype)
            if hasattr(self.model, "apply_precision_policy"):
                self.model.apply_precision_policy()

        # Compile callables rather than wrapping modules, keeping checkpoint
        # keys and the DDP parameter/bucket layout unchanged.
        raw_model = self._unwrap_model()
        if bool(_cfg_get(cfg, "train_checkpoint_whole_mot_layer", False)):
            raw_model.mot.checkpoint_whole_layer = True
            self.logger.info("Enabled whole-layer MoT activation checkpointing")
        if bool(_cfg_get(cfg, "train_checkpoint_dino", False)):
            encoder = getattr(raw_model, "current_spatial_dino_encoder", None)
            if encoder is None:
                raise ValueError("train_checkpoint_dino requires a current spatial encoder")
            encoder.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.logger.info("Enabled non-reentrant DINO activation checkpointing")
        train_compile_options = {
            **torch._inductor.list_mode_options(str(_cfg_get(cfg, "train_compile_mode", "default") or "default")),
            "emulate_precision_casts": False,
        }
        if (train_compile_options.get("triton.cudagraphs", False)
                and getattr(getattr(raw_model, "vjepa_encoder", None), "_uses_cuda_graphs", False)):
            raise ValueError("Trainable modules must use max-autotune-no-cudagraphs when teacher CUDA Graphs mark independent inference steps")
        compile_mot = bool(_cfg_get(cfg, "train_compile_mot", False))
        if bool(_cfg_get(cfg, "train_compile_expert_blocks", False)) and not compile_mot:
            for expert in raw_model.mot.experts.values():
                for block in expert.blocks:
                    block.forward = torch.compile(
                        block.forward, dynamic=False,
                        options=train_compile_options,
                    )
            self.logger.info("Compiled trainable expert block callables")
        if compile_mot:
            raw_model.mot.forward = torch.compile(
                raw_model.mot.forward, dynamic=False,
                options=train_compile_options,
            )
            self.logger.info("Compiled the complete policy expert stack callable")
        if bool(_cfg_get(cfg, "train_compile_dino", False)):
            encoder = getattr(raw_model, "current_spatial_dino_encoder", None)
            if encoder is None:
                raise ValueError("train_compile_dino requires a current spatial encoder")
            encoder.model.forward = torch.compile(
                encoder.model.forward, dynamic=False,
                options=train_compile_options,
            )
            self.logger.info("Compiled trainable DINO callable")

        self.total_train_steps = self._resolve_total_steps()
        self.ipe = self._resolve_ipe()
        self.ipe_scale = self._resolve_ipe_scale()
        self.schedule_total_steps, self.schedule_warmup_steps = self._resolve_schedule_lengths()
        self.ema_anneal_type = _cfg_get(self.cfg, "ema_anneal_type", None)
        self.end_ema = _cfg_get(self.cfg, "end_ema", None)
        if self.ema_anneal_type is not None:
            self.ema_anneal_type = str(self.ema_anneal_type).strip().lower()
            if self.ema_anneal_type not in {"linear", "cosine"}:
                raise ValueError(
                    f"Unsupported ema_anneal_type={self.ema_anneal_type!r}; "
                    "expected 'linear', 'cosine', or None."
                )
            if self.end_ema is None:
                raise ValueError("end_ema must be set when ema_anneal_type is enabled.")
            self.end_ema = float(self.end_ema)
        if self.rank == 0:
            self.logger.info(
                "Schedule scale: ipe=%.4f ipe_scale=%.4f lr_ema_steps=%.2f warmup_steps=%.2f",
                self.ipe,
                self.ipe_scale,
                self.schedule_total_steps,
                self.schedule_warmup_steps,
            )
            if self.ema_anneal_type is not None:
                self.logger.info(
                    "EMA anneal: type=%s start=%.6f end=%.6f",
                    self.ema_anneal_type,
                    float(_cfg_get(self.cfg, "compact_ema_decay", 0.996)),
                    float(self.end_ema),
                )
        if self.rank == 0:
            write_json(
                self.run_info_path,
                {
                    "checkpoint_dir": str(self.checkpoint_root),
                    "config_key": _cfg_get(self.cfg, "config_key"),
                    "config_label": _cfg_get(self.cfg, "__name__"),
                    "compact_latent_enabled": bool(_cfg_get(self.cfg, "compact_latent_enabled") or False),
                    "distributed_backend": self.distributed_backend,
                    "enable_future_loss": _resolve_enable_future_loss(self.cfg),
                    "ipe": float(self.ipe),
                    "ipe_scale": float(self.ipe_scale),
                    "lambda_compact_future": float(_cfg_get(self.cfg, "lambda_compact_future", 0.0)),
                    "lr_ema_schedule_steps": float(self.schedule_total_steps),
                    "lr_ema_warmup_steps": float(self.schedule_warmup_steps),
                    "ema_anneal_type": self.ema_anneal_type,
                    "end_ema": None if self.end_ema is None else float(self.end_ema),
                    "num_steps": int(self.total_train_steps),
                    "optimizer_sharding": str(_cfg_get(self.cfg, "optimizer_sharding", "none")),
                    "run_dir": str(self.save_root),
                    "run_name": self.run_name,
                    "dataset_repo_allowlist": _cfg_get(self.cfg, "dataset_repo_allowlist"),
                    "dataset_repos": list(getattr(self.train_dataset, "repo_list", ())),
                    "dataset_repo_roots": list(getattr(self.train_dataset, "repo_roots", ())),
                    "best_val_checkpoint_enabled": bool(self.best_val_checkpoint_enabled),
                    "best_val_metric": self.best_val_metric,
                    "best_val_mode": self.best_val_mode,
                    "val_eval_interval": int(self.val_eval_interval),
                    "val_set_proportion": float(self.val_set_proportion),
                    "val_eval_proportion": float(self.val_eval_proportion),
                    "val_num_batches": None if self.val_num_batches is None else int(self.val_num_batches),
                    "val_batch_size": int(self.val_batch_size),
                    "val_dataset_size": 0 if self.val_dataset is None else int(len(self.val_dataset)),
                },
            )

        self.optimizer_sharding = str(_cfg_get(cfg, "optimizer_sharding", "none")).lower()
        if self.optimizer_sharding not in {"none", "zero"}:
            raise ValueError(
                f"Unsupported optimizer_sharding={self.optimizer_sharding!r}; expected 'none' or 'zero'."
            )
        if self.optimizer_sharding == "zero" and self.distributed_backend != "ddp":
            raise ValueError("optimizer_sharding='zero' is only supported with distributed_backend='ddp'.")

        self.optimizer = self._build_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()
        self.online_vjepa = None
        if _cfg_get(cfg, "online_vjepa", False):
            from wan_va.modules.online_vjepa import CompiledVJEPATeacher
            self.online_vjepa = CompiledVJEPATeacher(
                self.device, single_frame=bool(_cfg_get(cfg, "online_vjepa_single_frame"))
            )

        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == "cuda" and self.dtype == torch.float16))
        self.use_autocast = self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)

        resume_from = _cfg_get(cfg, "resume_from")
        if resume_from:
            self._load_checkpoint(resume_from)

        if self.rank == 0:
            report = self._unwrap_model().parameter_report()
            self.logger.info(
                f"Model parameters: {report['total_params_m']:.1f}M total, "
                f"{report['trainable_params_m']:.1f}M trainable"
            )
            if os.environ.get("MODEL_COMPUTE_PROFILE", "0") == "1":
                raw_model = self._unwrap_model()
                total_params = sum(p.numel() for p in raw_model.parameters())
                trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
                parameter_bytes = sum(p.numel() * p.element_size() for p in raw_model.parameters())
                buffer_bytes = sum(b.numel() * b.element_size() for b in raw_model.buffers())
                # This is a capacity-planning reference only: AdamW implementations
                # may keep moments in parameter dtype rather than fp32. The actual
                # allocator measurement is emitted after a profiled optimizer step.
                adamw_two_fp32_state_bytes = trainable_params * 2 * torch.tensor([], dtype=torch.float32).element_size()
                print(
                    "MODEL_COMPUTE_MODEL "
                    f"total_params={total_params} trainable_params={trainable_params} "
                    f"param_mib={parameter_bytes / 1024**2:.2f} "
                    f"buffer_mib={buffer_bytes / 1024**2:.2f} "
                    f"adamw_two_fp32_state_mib_reference={adamw_two_fp32_state_bytes / 1024**2:.2f} "
                    f"param_dtype={self.dtype} local_batch={_cfg_require(self.cfg, 'batch_size')} "
                    f"world_size={self.world_size} global_batch={_cfg_require(self.cfg, 'batch_size') * self.world_size}",
                    flush=True,
                )

    def _init_probe_debugging(self) -> None:
        try:
            faulthandler.enable(all_threads=True)
        except Exception:
            pass
        if not self.debug_probe_enabled:
            return
        self._probe_emit(
            f"[probe][rank{self.rank}] enabled interval={self.debug_probe_interval} "
            f"timeout_sec={self.debug_probe_timeout_sec:.1f} rank0_only={self.debug_probe_rank0_only}",
            force=True,
        )
        if self.debug_probe_timeout_sec > 0:
            self._probe_watchdog_thread = threading.Thread(
                target=self._probe_watchdog_main,
                name=f"probe-watchdog-rank{self.rank}",
                daemon=True,
            )
            self._probe_watchdog_thread.start()

    def _probe_should_log(self, step: int) -> bool:
        if not self.debug_probe_enabled:
            return False
        if self.debug_probe_rank0_only and self.rank != 0:
            return False
        return (int(step) % self.debug_probe_interval) == 0

    def _probe_emit(self, message: str, *, force: bool = False) -> None:
        if not force and not self.debug_probe_enabled:
            return
        print(message, file=sys.stderr, flush=True)
        try:
            with open(self.debug_probe_log_path, "a", encoding="utf-8") as f:
                f.write(message + "\n")
        except Exception:
            pass

    def _probe_touch(self, stage: str, *, step: Optional[int] = None, micro_idx: Optional[int] = None, force: bool = False) -> None:
        now = time.monotonic()
        step_value = self.step if step is None else int(step)
        self._probe_last_stage = stage
        self._probe_last_time = now
        self._probe_dumped_stage_key = None
        if not force and not self._probe_should_log(step_value):
            return
        msg = (
            f"[probe][rank{self.rank}] step={step_value} micro={-1 if micro_idx is None else int(micro_idx)} "
            f"t={now:.3f} stage={stage}"
        )
        self._probe_emit(msg, force=True)

    def _probe_watchdog_main(self) -> None:
        while not self._probe_watchdog_stop.wait(timeout=5.0):
            idle_sec = time.monotonic() - self._probe_last_time
            if idle_sec < self.debug_probe_timeout_sec:
                continue
            stage_key = (self.step, self._probe_last_stage)
            if self._probe_dumped_stage_key == stage_key:
                continue
            self._probe_dumped_stage_key = stage_key
            header = (
                f"[watchdog][rank{self.rank}] stalled_for={idle_sec:.1f}s "
                f"step={self.step} stage={self._probe_last_stage}; dumping traceback"
            )
            self._probe_emit(header, force=True)
            try:
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            except Exception:
                pass
            try:
                with open(self.debug_probe_log_path, "a", encoding="utf-8") as f:
                    faulthandler.dump_traceback(file=f, all_threads=True)
            except Exception:
                pass

    def _unwrap_model(self):
        if isinstance(self.model, DDP):
            return self.model.module
        if _HAS_FSDP and isinstance(self.model, FSDP):
            return self.model.module
        return self.model

    @torch.no_grad()
    def _evaluate_once(self) -> Optional[Dict[str, float]]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None

        was_training = bool(self.model.training)
        self.model.eval()
        try:
            if self.val_eval_proportion <= 0.0:
                return None

            eval_seed = int(_cfg_get(self.cfg, "val_set_seed") or _cfg_get(self.cfg, "seed") or 42)
            rng = torch.Generator(device="cpu").manual_seed(eval_seed + int(self.step))
            total_val_samples = int(len(self.val_dataset))
            target_samples = int(math.ceil(total_val_samples * self.val_eval_proportion))
            target_samples = max(1, min(total_val_samples, target_samples))
            if self.val_num_batches is not None:
                max_samples_by_batches = int(self.val_num_batches) * int(self.val_batch_size) * max(self.world_size, 1)
                target_samples = min(target_samples, max_samples_by_batches)

            perm = torch.randperm(total_val_samples, generator=rng)
            selected_indices = perm[:target_samples].tolist()
            local_indices = selected_indices[self.rank::self.world_size]

            require_text_emb = bool(_cfg_require(self.cfg, "return_text_emb"))
            keep_dino_spatial_on_cpu = bool(_cfg_get(self.cfg, "compact_latent_enabled") or False)
            local_sums = {
                "val/loss": torch.zeros((), device=self.device, dtype=torch.float32),
                "val/action": torch.zeros((), device=self.device, dtype=torch.float32),
                "val/compact_future": torch.zeros((), device=self.device, dtype=torch.float32),
            }
            local_count = torch.zeros((), device=self.device, dtype=torch.float32)
            local_batches = 0

            for start in range(0, len(local_indices), self.val_batch_size):
                batch_indices = local_indices[start : start + self.val_batch_size]
                if not batch_indices:
                    continue
                samples = [self.val_dataset[int(idx)] for idx in batch_indices]
                batch = semantic_chunk_collate_fn(samples)
                online_pixels = batch.get("online_vjepa_pixels")
                batch = training_batch_to_device(
                    batch,
                    self.device,
                    require_text_emb=require_text_emb,
                    model_dtype=self.dtype,
                    keep_dino_spatial_on_cpu=keep_dino_spatial_on_cpu,
                )
                if self.online_vjepa is not None:
                    batch["anchor_dino_spatial"], batch["dino_spatial"] = self.online_vjepa(online_pixels)
                if require_text_emb and "text_emb" not in batch:
                    raise RuntimeError("Validation batch is missing text_emb while return_text_emb=True.")

                context, context_mask = build_context(batch, self.cfg)
                with self._autocast_ctx():
                    out = self.model(
                        input_pixels=batch["input_pixels"],
                        anchor_dino_cls=batch["anchor_dino_cls"],
                        anchor_dino_registers=batch["anchor_dino_registers"],
                        anchor_dino_spatial=batch["anchor_dino_spatial"],
                        actions=batch["actions"],
                        dino_spatial=batch["dino_spatial"],
                        dino_cls=batch["dino_cls"],
                        actions_mask=batch["actions_mask"],
                        action_is_pad=batch["action_is_pad"],
                        teacher_is_pad=batch["teacher_is_pad"],
                        teacher_frame_offsets=batch.get("teacher_frame_offsets", None),
                        context=context,
                        context_mask=context_mask,
                        proprio=batch.get("proprio", None),
                    )

                batch_size = int(batch["actions"].shape[0])
                batch_weight = torch.tensor(float(batch_size), device=self.device, dtype=torch.float32)
                local_sums["val/loss"] += out["loss"].detach().float() * batch_weight
                local_sums["val/action"] += out["action_loss"].detach().float() * batch_weight
                local_sums["val/compact_future"] += out["compact_future_loss"].detach().float() * batch_weight
                local_count += batch_weight
                local_batches += 1

            local_metrics = torch.stack(
                [
                    local_sums["val/loss"],
                    local_sums["val/action"],
                    local_sums["val/compact_future"],
                    local_count,
                    torch.tensor(float(local_batches), device=self.device, dtype=torch.float32),
                    torch.tensor(float(len(local_indices)), device=self.device, dtype=torch.float32),
                    torch.tensor(float(target_samples), device=self.device, dtype=torch.float32),
                ]
            )
            if dist.is_initialized():
                dist.all_reduce(local_metrics, op=dist.ReduceOp.SUM)

            total_count = float(local_metrics[3].item())
            if total_count <= 0:
                return None

            metrics = {
                "val/loss": float((local_metrics[0] / local_metrics[3]).item()),
                "val/action": float((local_metrics[1] / local_metrics[3]).item()),
                "val/compact_future": float((local_metrics[2] / local_metrics[3]).item()),
                "val/num_samples": total_count,
                "val/num_batches": float(local_metrics[4].item()),
                "val/coverage": float(local_metrics[6].item()) / float(total_val_samples),
            }
            metrics["val/total"] = metrics["val/loss"]
            return metrics
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if was_training:
                self.model.train()

    def _uses_zero_optimizer(self) -> bool:
        return self.optimizer_sharding == "zero"

    def _build_optimizer(self):
        param_groups = self._build_optimizer_param_groups()
        common_kwargs = {
            "betas": (float(_cfg_require(self.cfg, "beta1")), float(_cfg_require(self.cfg, "beta2"))),
            "eps": 1e-8,
            "weight_decay": float(_cfg_require(self.cfg, "weight_decay")),
        }

        if self._uses_zero_optimizer():
            if ZeroRedundancyOptimizer is None:
                raise ImportError(
                    "optimizer_sharding='zero' requires torch.distributed.optim.ZeroRedundancyOptimizer."
                )
            optimizer = ZeroRedundancyOptimizer(
                param_groups,
                optimizer_class=torch.optim.AdamW,
                **common_kwargs,
            )
            fused_enabled = False
            optimizer_name = "zero+adamw"
        else:
            fused_enabled = torch.cuda.is_available()
            optimizer = torch.optim.AdamW(
                param_groups,
                fused=fused_enabled,
                **common_kwargs,
            )
            optimizer_name = "adamw"

        if self.rank == 0:
            self.logger.info(
                "Optimizer mode: backend=%s optimizer=%s optimizer_sharding=%s fused=%s",
                self.distributed_backend,
                optimizer_name,
                self.optimizer_sharding,
                fused_enabled,
            )
        return optimizer

    def _build_optimizer_param_groups(self):
        base_lr = float(_cfg_require(self.cfg, "learning_rate"))
        video_lr_multiplier = float(_cfg_get(self.cfg, "video_lr_multiplier", 1.0))
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if abs(video_lr_multiplier - 1.0) < 1e-12:
            return [{"params": trainable_params, "lr": base_lr}]

        unwrapped = self._unwrap_model()
        if not hasattr(unwrapped, "video_parameter_ids"):
            return [{"params": trainable_params, "lr": base_lr}]

        video_param_ids = unwrapped.video_parameter_ids()
        base_params = []
        video_params = []
        for param in trainable_params:
            if id(param) in video_param_ids:
                video_params.append(param)
            else:
                base_params.append(param)

        if not video_params:
            self.logger.warning(
                "video_lr_multiplier=%.3f was set, but no video parameters were matched; using base LR for all params.",
                video_lr_multiplier,
            )
            return [{"params": trainable_params, "lr": base_lr}]

        video_lr = base_lr * video_lr_multiplier
        if self.rank == 0:
            self.logger.info(
                "Optimizer param groups: base_lr=%.3e params=%.1fM, video_lr=%.3e params=%.1fM",
                base_lr,
                sum(p.numel() for p in base_params) / 1e6,
                video_lr,
                sum(p.numel() for p in video_params) / 1e6,
            )
        return [
            {"params": base_params, "lr": base_lr},
            {"params": video_params, "lr": video_lr},
        ]

    def _estimate_steps_per_epoch(self) -> int:
        dataset_len = len(self.train_dataset)
        batch_size = int(_cfg_require(self.cfg, "batch_size"))
        gas = int(_cfg_require(self.cfg, "gradient_accumulation_steps"))
        global_batch = batch_size * self.world_size * gas
        return max(math.ceil(dataset_len / global_batch), 1)

    def _resolve_total_steps(self) -> int:
        num_steps = _cfg_get(self.cfg, "num_steps")
        num_epochs = _cfg_get(self.cfg, "num_epochs")
        steps_per_epoch = self._estimate_steps_per_epoch()

        if num_steps is not None and int(num_steps) > 0:
            total_steps = int(num_steps)
            equivalent_epochs = total_steps / max(steps_per_epoch, 1)
            self.logger.info(
                "Training budget: num_steps=%d (explicit). "
                "steps_per_epoch=%d (len=%d, batch=%d, world=%d, gas=%d). "
                "Equivalent epochs ≈ %.2f.",
                total_steps,
                steps_per_epoch,
                len(self.train_dataset),
                int(_cfg_require(self.cfg, "batch_size")),
                self.world_size,
                int(_cfg_require(self.cfg, "gradient_accumulation_steps")),
                equivalent_epochs,
            )
        elif num_epochs is not None and int(num_epochs) > 0:
            num_epochs = int(num_epochs)
            total_steps = num_epochs * steps_per_epoch
            self.logger.info(
                "Training budget: num_epochs=%d -> total_steps=%d. "
                "steps_per_epoch=%d (len=%d, batch=%d, world=%d, gas=%d).",
                num_epochs,
                total_steps,
                steps_per_epoch,
                len(self.train_dataset),
                int(_cfg_require(self.cfg, "batch_size")),
                self.world_size,
                int(_cfg_require(self.cfg, "gradient_accumulation_steps")),
            )
        else:
            raise ValueError(
                "Either num_steps or num_epochs must be set to a positive value. "
                f"Got num_steps={num_steps!r}, num_epochs={num_epochs!r}."
            )

        self.steps_per_epoch = steps_per_epoch
        _set_cfg(self.cfg, "num_steps", total_steps)
        return total_steps

    def _resolve_ipe(self) -> float:
        ipe = float(_cfg_get(self.cfg, "ipe", 1.0) or 1.0)
        if ipe <= 0.0:
            raise ValueError(f"ipe must be positive, got {ipe}")
        return ipe

    def _resolve_ipe_scale(self) -> float:
        ipe_scale = float(_cfg_get(self.cfg, "ipe_scale", 1.0) or 1.0)
        if ipe_scale <= 0.0:
            raise ValueError(f"ipe_scale must be positive, got {ipe_scale}")
        return ipe_scale

    def _scaled_schedule_length(self, base_steps: int, scale: float) -> float:
        return max(float(base_steps) * scale, 1.0)

    def _resolve_schedule_lengths(self) -> tuple[float, float]:
        total_steps = max(int(_cfg_require(self.cfg, "num_steps")), 1)
        warmup_steps = max(int(_cfg_require(self.cfg, "warmup_steps")), 0)
        scaled_total_steps = self._scaled_schedule_length(total_steps, self.ipe_scale)
        scaled_warmup_steps = min(
            self._scaled_schedule_length(warmup_steps, self.ipe),
            max(scaled_total_steps - 1.0, 0.0),
        )
        return scaled_total_steps, scaled_warmup_steps

    def _resolve_ema_decay(self, step_after_update: int) -> float:
        start_ema = float(_cfg_get(self.cfg, "compact_ema_decay", 0.996))
        anneal_type = _cfg_get(self.cfg, "ema_anneal_type", None)
        end_ema = _cfg_get(self.cfg, "end_ema", None)
        if anneal_type is None or end_ema is None:
            return start_ema

        anneal_type = str(anneal_type).strip().lower()
        end_ema = float(end_ema)
        schedule_steps = max(self.schedule_total_steps, 1.0)
        progress = min(max(float(step_after_update) / schedule_steps, 0.0), 1.0)
        return _resolve_schedule_anneal(start_ema, end_ema, progress, anneal_type)

    def _build_lr_scheduler(self):
        scheduler_type = str(_cfg_get(self.cfg, "lr_scheduler_type", "cosine")).lower()
        lr_scheduler_eta_min = float(_cfg_get(self.cfg, "lr_scheduler_eta_min", 5e-5))
        total_steps = self.schedule_total_steps
        warmup_steps = self.schedule_warmup_steps
        remaining_steps = max(total_steps - warmup_steps, 1.0)
        min_lr_ratio = lr_scheduler_eta_min / float(_cfg_require(self.cfg, "learning_rate"))
        min_lr_ratio = max(float(min_lr_ratio), 0.0)

        if scheduler_type not in {"cosine", "constant"}:
            raise ValueError(f"Unsupported lr_scheduler_type={scheduler_type!r}; expected 'cosine' or 'constant'")

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                start = 1.0 / max(warmup_steps, 1.0)
                return start + (1.0 - start) * (step / max(warmup_steps, 1.0))
            if scheduler_type == "constant":
                return 1.0
            progress = min(max((step - warmup_steps) / remaining_steps, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _autocast_ctx(self):
        if self.use_autocast:
            return torch.autocast(device_type="cuda", dtype=self.dtype)
        return nullcontext()

    def _write_checkpoint_metadata(
        self,
        metadata_path: Path,
        ckpt_path: Path,
        current_epoch: int,
        extra: Optional[Dict[str, Any]] = None,
    ):
        if self.rank != 0:
            return
        payload = {
            "checkpoint": str(ckpt_path),
            "epoch": int(current_epoch),
            "run_dir": str(self.save_root),
            "step": int(self.step),
        }
        if extra:
            payload.update(extra)
        write_json(metadata_path, payload)

    def _write_latest_checkpoint_metadata(self, ckpt_path: Path, current_epoch: int):
        self._write_checkpoint_metadata(self.latest_checkpoint_path, ckpt_path, current_epoch)

    def _restore_best_metric_value_from_metadata(self, metadata_path: Path) -> Optional[float]:
        if not metadata_path.is_file():
            return None
        try:
            payload = read_json(metadata_path)
        except Exception as exc:
            self.logger.warning("Failed to read checkpoint metadata %s: %s", metadata_path, exc)
            return None
        metric_value = payload.get("metric_value")
        if metric_value is None:
            return None
        try:
            return float(metric_value)
        except (TypeError, ValueError):
            self.logger.warning("Invalid metric_value=%r in %s", metric_value, metadata_path)
            return None

    def _restore_best_checkpoint_trackers(self) -> None:
        self.best_val_metric_value = self._restore_best_metric_value_from_metadata(self.best_checkpoint_info_path)
        self.best_action_metric_value = self._restore_best_metric_value_from_metadata(
            self.best_action_checkpoint_info_path
        )

    def _write_best_checkpoint_metadata(
        self,
        metadata_path: Path,
        ckpt_path: Path,
        current_epoch: int,
        *,
        metric_name: str,
        metric_value: float,
        metrics: Optional[Dict[str, float]] = None,
    ):
        extra: Dict[str, Any] = {
            "metric_name": str(metric_name),
            "metric_value": float(metric_value),
        }
        if metrics:
            extra["metrics"] = {str(k): float(v) for k, v in metrics.items()}
        self._write_checkpoint_metadata(
            metadata_path,
            ckpt_path,
            current_epoch,
            extra=extra,
        )

    def _save_checkpoint(self, ckpt_path: Optional[Path] = None, *, update_latest_metadata: bool = True) -> int:
        ckpt_path = ckpt_path or (self.checkpoint_root / f"checkpoint_step_{self.step}.pt")
        current_epoch = self.step // max(self.steps_per_epoch, 1)
        config_overrides = _collect_checkpoint_config_overrides(self.cfg)
        if self.distributed_backend == "fsdp":
            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, save_policy):
                state_dict = self.model.state_dict()
            if self.rank == 0:
                payload = {
                    "state_dict": state_dict,
                    "model_config": self._unwrap_model().config.__dict__,
                    "config_overrides": config_overrides,
                    "step": self.step,
                    "epoch": current_epoch,
                    "parameter_report": self._unwrap_model().parameter_report(),
                    "extra": {"config_name": _cfg_require(self.cfg, "__name__")},
                }
                torch.save(payload, ckpt_path)
                if update_latest_metadata:
                    self._write_latest_checkpoint_metadata(ckpt_path, current_epoch)
                self.logger.info(f"Saved checkpoint to {ckpt_path} (step={self.step}, epoch={current_epoch})")
        elif self.distributed_backend == "fsdp2":
            if _HAS_STATE_DICT_API:
                state_dict = get_model_state_dict(
                    self.model,
                    options=StateDictOptions(full_state_dict=True, cpu_offload=True),
                )
                if self.rank == 0:
                    payload = {
                        "state_dict": state_dict,
                        "model_config": self._unwrap_model().config.__dict__,
                        "config_overrides": config_overrides,
                        "step": self.step,
                        "epoch": current_epoch,
                        "parameter_report": self._unwrap_model().parameter_report(),
                        "extra": {"config_name": _cfg_require(self.cfg, "__name__")},
                    }
                    torch.save(payload, ckpt_path)
                    if update_latest_metadata:
                        self._write_latest_checkpoint_metadata(ckpt_path, current_epoch)
                    self.logger.info(f"Saved checkpoint to {ckpt_path} (step={self.step}, epoch={current_epoch})")
            elif self.rank == 0:
                self.logger.warning(
                    "FSDP2 state_dict API unavailable; falling back to plain model save without optimizer state."
                )
                save_semantic_mot_checkpoint(
                    model=self._unwrap_model(),
                    path=str(ckpt_path),
                    optimizer=None,
                    step=self.step,
                    config_overrides=config_overrides,
                    extra={"config_name": _cfg_require(self.cfg, "__name__"), "epoch": current_epoch},
                )
                if update_latest_metadata:
                    self._write_latest_checkpoint_metadata(ckpt_path, current_epoch)
                self.logger.info(f"Saved checkpoint to {ckpt_path} (step={self.step}, epoch={current_epoch})")
        else:
            if self._uses_zero_optimizer():
                if ZeroRedundancyOptimizer is None or not isinstance(self.optimizer, ZeroRedundancyOptimizer):
                    raise RuntimeError("optimizer_sharding='zero' expected a ZeroRedundancyOptimizer instance.")
                if self.rank == 0:
                    payload = {
                        "state_dict": self._unwrap_model().state_dict(),
                        "model_config": asdict(self._unwrap_model().config),
                        "config_overrides": config_overrides,
                        "parameter_report": self._unwrap_model().parameter_report(),
                        "step": self.step,
                        "extra": {
                            "config_name": _cfg_require(self.cfg, "__name__"),
                            "epoch": current_epoch,
                        },
                    }
                    torch.save(payload, ckpt_path)
                    if update_latest_metadata:
                        self._write_latest_checkpoint_metadata(ckpt_path, current_epoch)
                    self.logger.info(f"Saved checkpoint to {ckpt_path} (step={self.step}, epoch={current_epoch})")
            elif self.rank == 0:
                save_semantic_mot_checkpoint(
                    model=self._unwrap_model(),
                    path=str(ckpt_path),
                    optimizer=None,
                    step=self.step,
                    config_overrides=config_overrides,
                    extra={"config_name": _cfg_require(self.cfg, "__name__"), "epoch": current_epoch},
                )
                if update_latest_metadata:
                    self._write_latest_checkpoint_metadata(ckpt_path, current_epoch)
                self.logger.info(f"Saved checkpoint to {ckpt_path} (step={self.step}, epoch={current_epoch})")
        if self.rank == 0 and self.checkpoint_keep_last_n > 0:
            regular_checkpoints = sorted(
                (
                    path
                    for path in self.checkpoint_root.glob("checkpoint_step_*.pt")
                    if path.is_file() and re.fullmatch(r"checkpoint_step_\d+\.pt", path.name)
                ),
                key=lambda path: int(re.search(r"(\d+)", path.stem).group(1)),
                reverse=True,
            )
            # Always retain the checkpoint just written. A reused run directory may
            # contain a checkpoint with a larger step from an earlier experiment.
            current_checkpoint = ckpt_path.resolve()
            retained = {current_checkpoint}
            for path in regular_checkpoints:
                if len(retained) >= self.checkpoint_keep_last_n:
                    break
                retained.add(path.resolve())
            stale_checkpoints = [path for path in regular_checkpoints if path.resolve() not in retained]
            for stale_checkpoint in stale_checkpoints:
                stale_checkpoint.unlink()
                self.logger.info("Removed stale checkpoint: %s", stale_checkpoint)

        if dist.is_initialized():
            dist.barrier()
        return current_epoch

    def _maybe_save_best_checkpoint_for_metric(
        self,
        *,
        enabled: bool,
        metric_name: str,
        metric_mode: str,
        metadata_path: Path,
        checkpoint_path: Path,
        best_so_far: Optional[float],
        val_metrics: Dict[str, float],
    ) -> Optional[float]:
        if not enabled:
            return best_so_far
        if metric_mode not in {"min", "max"}:
            raise ValueError(f"Unsupported metric_mode={metric_mode!r}; expected 'min' or 'max'.")
        if metric_name not in val_metrics:
            raise KeyError(
                f"Configured metric={metric_name!r} is not present in validation metrics: "
                f"{sorted(val_metrics.keys())}"
            )
        metric_value = float(val_metrics[metric_name])
        if best_so_far is None:
            improved = True
        elif metric_mode == "min":
            improved = metric_value < best_so_far
        else:
            improved = metric_value > best_so_far
        if not improved:
            return best_so_far

        current_epoch = self._save_checkpoint(checkpoint_path, update_latest_metadata=False)
        self._write_best_checkpoint_metadata(
            metadata_path,
            checkpoint_path,
            current_epoch,
            metric_name=metric_name,
            metric_value=metric_value,
            metrics=val_metrics,
        )
        if self.rank == 0:
            self.logger.info(
                "Updated best checkpoint: metric=%s value=%.6f path=%s",
                metric_name,
                metric_value,
                checkpoint_path,
            )
        return metric_value

    def _maybe_save_best_val_checkpoint(self, val_metrics: Dict[str, float]):
        self.best_val_metric_value = self._maybe_save_best_checkpoint_for_metric(
            enabled=self.best_val_checkpoint_enabled,
            metric_name=self.best_val_metric,
            metric_mode=self.best_val_mode,
            metadata_path=self.best_checkpoint_info_path,
            checkpoint_path=self.best_checkpoint_path,
            best_so_far=self.best_val_metric_value,
            val_metrics=val_metrics,
        )

    def _maybe_save_best_action_checkpoint(self, val_metrics: Dict[str, float]):
        self.best_action_metric_value = self._maybe_save_best_checkpoint_for_metric(
            enabled=True,
            metric_name=self.best_action_metric,
            metric_mode="min",
            metadata_path=self.best_action_checkpoint_info_path,
            checkpoint_path=self.best_action_checkpoint_path,
            best_so_far=self.best_action_metric_value,
            val_metrics=val_metrics,
        )

    def _load_checkpoint(self, path: str):
        self.logger.info(f"Loading checkpoint from {path}")
        state_dict_keys = None
        if self.distributed_backend == "fsdp2":
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "state_dict" not in payload:
                raise ValueError(f"Invalid FSDP2 checkpoint payload format: {path}")
            state_dict_keys = tuple(payload["state_dict"].keys())
            if _HAS_STATE_DICT_API:
                set_model_state_dict(
                    self.model,
                    model_state_dict=payload["state_dict"],
                    options=StateDictOptions(full_state_dict=True, strict=False),
                )
                if "optimizer" in payload:
                    set_optimizer_state_dict(
                        self.model,
                        self.optimizer,
                        optim_state_dict=payload["optimizer"],
                        options=StateDictOptions(full_state_dict=True, strict=False),
                    )
            else:
                self._unwrap_model().load_state_dict(payload["state_dict"], strict=False)
                if "optimizer" in payload:
                    self.optimizer.load_state_dict(payload["optimizer"])
            self.step = int(payload.get("step", 0))
            self._post_load_checkpoint(state_dict_keys)
            self.logger.info(f"Resumed model weights from step {self.step}")
            return

        payload = load_semantic_mot_checkpoint(self._unwrap_model(), path, optimizer=None, strict=False, map_location="cpu")
        if isinstance(payload, dict):
            state_dict = payload.get("state_dict")
            if isinstance(state_dict, dict):
                state_dict_keys = tuple(state_dict.keys())
        if (
            self.distributed_backend == "fsdp"
            and isinstance(payload, dict)
            and "optimizer" in payload
            and hasattr(FSDP, "optim_state_dict_to_load")
        ):
            optim_state = FSDP.optim_state_dict_to_load(
                model=self.model,
                optim=self.optimizer,
                optim_state_dict=payload["optimizer"],
            )
            self.optimizer.load_state_dict(optim_state)
        elif self._uses_zero_optimizer() and isinstance(payload, dict) and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        elif isinstance(payload, dict) and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.step = int(payload.get("step", 0) if isinstance(payload, dict) else 0)
        self._post_load_checkpoint(state_dict_keys)
        self.logger.info(f"Resumed model weights from step {self.step}")

    def _post_load_checkpoint(self, state_dict_keys: Optional[tuple[str, ...]]):
        raw_model = self._unwrap_model()
        if not hasattr(raw_model, "reset_compactor_ema_from_compactor"):
            return
        if not state_dict_keys or not any(key.startswith("compactor_ema.") for key in state_dict_keys):
            raw_model.reset_compactor_ema_from_compactor()

    def train(self):
        model_compute_profile = os.environ.get("MODEL_COMPUTE_PROFILE", "0") == "1"
        num_steps = int(os.environ.get("MODEL_COMPUTE_STEPS", "1")) if model_compute_profile else self.total_train_steps
        save_interval = int(_cfg_require(self.cfg, "save_interval"))
        dense_save_interval = int(_cfg_get(self.cfg, "dense_save_interval", save_interval))
        dense_save_last_steps = int(_cfg_get(self.cfg, "dense_save_last_steps", 0))
        dense_save_windows_cfg = _cfg_get(self.cfg, "dense_save_windows", ())
        gc_interval = int(_cfg_require(self.cfg, "gc_interval"))
        max_grad_norm = float(_cfg_require(self.cfg, "max_grad_norm"))
        if save_interval <= 0:
            raise ValueError(f"save_interval must be positive, got {save_interval}")
        if dense_save_interval <= 0:
            raise ValueError(f"dense_save_interval must be positive, got {dense_save_interval}")
        if dense_save_last_steps < 0:
            raise ValueError(f"dense_save_last_steps must be non-negative, got {dense_save_last_steps}")
        dense_save_windows = []
        for window_idx, window in enumerate(dense_save_windows_cfg or ()):
            if isinstance(window, dict):
                start_step = int(window["start_step"])
                end_step = int(window["end_step"])
                interval = int(window.get("interval", dense_save_interval))
            else:
                if len(window) != 3:
                    raise ValueError(
                        "dense_save_windows entries must be dicts or (start_step, end_step, interval) tuples; "
                        f"got {window!r} at index {window_idx}"
                    )
                start_step, end_step, interval = (int(v) for v in window)
            if interval <= 0:
                raise ValueError(f"dense_save_windows[{window_idx}] interval must be positive, got {interval}")
            if start_step < 0 or end_step < 0:
                raise ValueError(
                    f"dense_save_windows[{window_idx}] start/end must be non-negative, "
                    f"got start={start_step}, end={end_step}"
                )
            if end_step < start_step:
                raise ValueError(
                    f"dense_save_windows[{window_idx}] end_step must be >= start_step, "
                    f"got start={start_step}, end={end_step}"
                )
            dense_save_windows.append((start_step, end_step, interval))

        loader_iter = iter(self.train_loader)
        accum_loss, accum_action, accum_compact_future = [], [], []
        accum_z_full_std, accum_z_core_std, accum_zf_std = [], [], []
        accum_abs_std, accum_rtc_delay = [], []
        accum_action_realign, accum_action_realign_ratio = [], []
        current_epoch = self.step // max(self.steps_per_epoch, 1)
        batch_in_epoch = self.step % max(self.steps_per_epoch, 1)

        if current_epoch > 0 or batch_in_epoch > 0:
            if isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(current_epoch)
            elif hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(current_epoch)
            if self.rank == 0:
                self.logger.info(
                    "Resume: step=%d, epoch=%d, batch_in_epoch=%d, steps_per_epoch=%d",
                    self.step, current_epoch, batch_in_epoch, self.steps_per_epoch,
                )

        pbar = tqdm(total=num_steps, disable=self.rank != 0, dynamic_ncols=True, initial=self.step, desc="Training")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        speedtest_profile = os.environ.get("SPEEDTEST_PROFILE", "0") == "1"
        if speedtest_profile and self.device.type == "cuda":
            # Reset after model/optimizer construction so this captures the
            # peak working-set memory of the speed-test loop, including
            # activations, while retaining the baseline allocations.
            torch.cuda.reset_peak_memory_stats(self.device)
        if speedtest_profile and self.rank == 0:
            print(
                "SPEEDTEST_CONFIG "
                f"use_gradient_checkpointing={bool(_cfg_get(self.cfg, 'use_gradient_checkpointing', False))} "
                f"distributed_backend={self.distributed_backend} "
                f"optimizer_sharding={self.optimizer_sharding}",
                flush=True,
            )
        if model_compute_profile and self.device.type == "cuda":
            # Model/optimizer allocations have already happened. From here, peak
            # memory captures the realistic steady-state training footprint.
            torch.cuda.reset_peak_memory_stats(self.device)
        # This is enabled only by model_compute.py, never by speedtest.py.
        # PyTorch only assigns FLOPs to operators it recognizes (not every
        # fused/custom attention kernel), so the result is a lower bound.

        while self.step < num_steps:
            speedtest_step_start = time.perf_counter() if speedtest_profile else None
            profile_this_step = model_compute_profile and self.rank == 0 and self.step == 0
            micro_idx = 0
            while micro_idx < self.gradient_accumulation_steps:
                self._probe_touch("fetch_batch:start", step=self.step, micro_idx=micro_idx)
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    current_epoch += 1
                    if isinstance(self.train_loader.sampler, DistributedSampler):
                        self.train_loader.sampler.set_epoch(current_epoch)
                    elif hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
                        self.train_loader.sampler.set_epoch(current_epoch)
                    loader_iter = iter(self.train_loader)
                    batch = next(loader_iter)
                    if self.rank == 0:
                        self.logger.info("Epoch %d completed, starting epoch %d (step %d/%d)", current_epoch - 1, current_epoch, self.step, num_steps)
                except Exception as exc:
                    self._probe_touch(
                        f"fetch_batch:error:{type(exc).__name__}",
                        step=self.step,
                        micro_idx=micro_idx,
                        force=True,
                    )
                    self._probe_emit(
                        f"[probe][rank{self.rank}] fetch_batch exception repr={exc!r} str={exc}",
                        force=True,
                    )
                    raise
                self._probe_touch("fetch_batch:done", step=self.step, micro_idx=micro_idx)

                require_text_emb = bool(_cfg_require(self.cfg, "return_text_emb"))
                self._probe_touch("to_device:start", step=self.step, micro_idx=micro_idx)
                online_pixels = batch.get("online_vjepa_pixels")
                batch = training_batch_to_device(
                    batch,
                    self.device,
                    require_text_emb=require_text_emb,
                    model_dtype=self.dtype,
                    keep_dino_spatial_on_cpu=(
                        bool(_cfg_get(self.cfg, "compact_latent_enabled") or False)
                    ),
                )
                self._probe_touch("to_device:done", step=self.step, micro_idx=micro_idx)
                if self.online_vjepa is not None:
                    batch["anchor_dino_spatial"], batch["dino_spatial"] = self.online_vjepa(online_pixels)
                if require_text_emb and "text_emb" not in batch:
                    raise RuntimeError(
                        "Config return_text_emb=True, but the current batch has no text_emb. "
                        "Most likely some fixed chunks do not have matching latent span pth files. "
                        "Make sure span files exist for every chunk, or keep allow_missing_latents=False."
                    )
                self._probe_touch("forward:start", step=self.step, micro_idx=micro_idx)
                context, context_mask = build_context(batch, self.cfg)
                # Profile one model forward only.  In particular, exclude input
                # preparation, backward, gradient clipping, and optimizer work.
                forward_profiler = None
                forward_start = None
                if profile_this_step and micro_idx == 0:
                    try:
                        from torch.profiler import ProfilerActivity, profile

                        forward_profiler = profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            with_flops=True,
                            record_shapes=True,
                            profile_memory=False,
                        )
                        forward_profiler.__enter__()
                        forward_start = time.perf_counter()
                    except Exception as exc:
                        print(f"MODEL_COMPUTE_FORWARD_FLOPS unavailable error={type(exc).__name__}:{exc}", flush=True)
                        forward_profiler = None
                with self._autocast_ctx():
                    out = self.model(
                        input_pixels=batch["input_pixels"],
                        anchor_dino_cls=batch["anchor_dino_cls"],
                        anchor_dino_registers=batch["anchor_dino_registers"],
                        anchor_dino_spatial=batch["anchor_dino_spatial"],
                        actions=batch["actions"],
                        dino_spatial=batch["dino_spatial"],
                        dino_cls=batch["dino_cls"],
                        actions_mask=batch["actions_mask"],
                        action_is_pad=batch["action_is_pad"],
                        teacher_is_pad=batch["teacher_is_pad"],
                        teacher_frame_offsets=batch.get("teacher_frame_offsets", None),
                        context=context,
                        context_mask=context_mask,
                        proprio=batch.get("proprio", None),
                    )
                    loss = out["loss"] / self.gradient_accumulation_steps
                if forward_profiler is not None:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    forward_elapsed = time.perf_counter() - float(forward_start)
                    forward_profiler.__exit__(None, None, None)
                    try:
                        events = forward_profiler.key_averages()
                        recognized_flops = sum(int(event.flops or 0) for event in events)
                        local_batch = int(_cfg_require(self.cfg, "batch_size"))
                        global_forward_flops = recognized_flops * self.world_size
                        top_ops = sorted(
                            ((event.key, int(event.flops or 0)) for event in events if event.flops),
                            key=lambda item: item[1], reverse=True,
                        )[:5]
                        top_ops_text = ",".join(f"{name}:{flops}" for name, flops in top_ops) or "none"
                        print(
                            "MODEL_COMPUTE_FORWARD_FLOPS "
                            f"step={self.step + 1} local_batch={local_batch} "
                            f"per_forward_flops_lower_bound={recognized_flops} "
                            f"per_sample_flops_lower_bound={recognized_flops / max(local_batch, 1):.0f} "
                            f"global_batch_forward_flops_lower_bound={global_forward_flops} "
                            f"forward_tflops_lower_bound={recognized_flops / forward_elapsed / 1e12:.4f} "
                            f"forward_elapsed_sec={forward_elapsed:.6f} top_ops={top_ops_text}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"MODEL_COMPUTE_FORWARD_FLOPS unavailable error={type(exc).__name__}:{exc}", flush=True)
                self._probe_touch("forward:done", step=self.step, micro_idx=micro_idx)
                if model_compute_profile:
                    # The command is intentionally a forward-complexity probe,
                    # not a one-step training benchmark.
                    pbar.close()
                    return
                self._probe_touch("backward:start", step=self.step, micro_idx=micro_idx)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                self._probe_touch("backward:done", step=self.step, micro_idx=micro_idx)

                if bool(_cfg_get(self.cfg, "debug_grad_after_backward")):
                    debug_specific_gradients(self._unwrap_model(), idx_list=_cfg_get(self.cfg, "debug_layers", []))

                accum_loss.append(out["loss"].detach())
                accum_action.append(out["action_loss"].detach())
                accum_compact_future.append(out["compact_future_loss"].detach())
                if "z_now_full_std" in out:
                    accum_z_full_std.append(out["z_now_full_std"].detach())
                if "z_now_core_std" in out:
                    accum_z_core_std.append(out["z_now_core_std"].detach())
                if "z_future_target_full_std" in out:
                    accum_zf_std.append(out["z_future_target_full_std"].detach())
                if "abs_token_std" in out:
                    accum_abs_std.append(out["abs_token_std"].detach())
                if "rtc_training_delay" in out:
                    accum_rtc_delay.append(out["rtc_training_delay"].detach())
                if "action_realign_applied" in batch:
                    accum_action_realign.append(batch["action_realign_applied"].float().mean().detach())
                if "action_realign_same_frame_ratio" in batch:
                    accum_action_realign_ratio.append(batch["action_realign_same_frame_ratio"].float().mean().detach())
                micro_idx += 1

            self._probe_touch("optimizer:start", step=self.step, micro_idx=micro_idx)
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            if self.distributed_backend in {"fsdp", "fsdp2"} and hasattr(self.model, "clip_grad_norm_"):
                total_norm = self.model.clip_grad_norm_(max_grad_norm)
            else:
                total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            if self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self._probe_touch("optimizer:done", step=self.step, micro_idx=micro_idx)

            # Update EMA compactor after real optimizer step
            raw_model = self._unwrap_model()
            ema_decay = self._resolve_ema_decay(self.step + 1)
            if hasattr(raw_model, "update_compactor_ema"):
                raw_model.update_compactor_ema(decay=ema_decay)

            self._probe_touch("metrics_reduce:start", step=self.step, micro_idx=micro_idx)
            mean_total = dist_mean_scalar(torch.stack(accum_loss).mean())
            mean_action = dist_mean_scalar(torch.stack(accum_action).mean())
            mean_compact_future = dist_mean_scalar(torch.stack(accum_compact_future).mean())
            had_z_full_std = bool(accum_z_full_std)
            had_zf_std = bool(accum_zf_std)
            had_abs_std = bool(accum_abs_std)
            had_rtc_delay = bool(accum_rtc_delay)
            had_action_realign = bool(accum_action_realign)
            mean_z_full_std = dist_mean_scalar(torch.stack(accum_z_full_std).mean()) if accum_z_full_std else 0.0
            mean_z_core_std = dist_mean_scalar(torch.stack(accum_z_core_std).mean()) if accum_z_core_std else 0.0
            mean_zf_std = dist_mean_scalar(torch.stack(accum_zf_std).mean()) if accum_zf_std else 0.0
            mean_abs_std = dist_mean_scalar(torch.stack(accum_abs_std).mean()) if accum_abs_std else 0.0
            mean_rtc_delay = dist_mean_scalar(torch.stack(accum_rtc_delay).mean()) if accum_rtc_delay else 0.0
            mean_action_realign = (
                dist_mean_scalar(torch.stack(accum_action_realign).mean()) if accum_action_realign else 0.0
            )
            mean_action_realign_ratio = (
                dist_mean_scalar(torch.stack(accum_action_realign_ratio).mean())
                if accum_action_realign_ratio else 0.0
            )
            accum_loss.clear(); accum_action.clear(); accum_compact_future.clear()
            accum_z_full_std.clear(); accum_z_core_std.clear(); accum_zf_std.clear()
            accum_abs_std.clear(); accum_rtc_delay.clear()
            accum_action_realign.clear(); accum_action_realign_ratio.clear()
            self._probe_touch("metrics_reduce:done", step=self.step, micro_idx=micro_idx)

            if speedtest_profile:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if self.rank == 0:
                    elapsed = time.perf_counter() - float(speedtest_step_start)
                    print(
                        f"SPEEDTEST_STEP step={self.step + 1} elapsed_sec={elapsed:.6f}",
                        flush=True,
                    )
                    if self.step + 1 == num_steps and self.device.type == "cuda":
                        mib = 1024**2
                        print(
                            "SPEEDTEST_MEMORY "
                            f"allocated_mib={torch.cuda.memory_allocated(self.device) / mib:.2f} "
                            f"reserved_mib={torch.cuda.memory_reserved(self.device) / mib:.2f} "
                            f"peak_allocated_mib={torch.cuda.max_memory_allocated(self.device) / mib:.2f} "
                            f"peak_reserved_mib={torch.cuda.max_memory_reserved(self.device) / mib:.2f}",
                            flush=True,
                        )

            if model_compute_profile and self.rank == 0 and self.step + 1 == num_steps and self.device.type == "cuda":
                mib = 1024**2
                print(
                    "MODEL_COMPUTE_MEMORY "
                    f"allocated_mib={torch.cuda.memory_allocated(self.device) / mib:.2f} "
                    f"reserved_mib={torch.cuda.memory_reserved(self.device) / mib:.2f} "
                    f"peak_allocated_mib={torch.cuda.max_memory_allocated(self.device) / mib:.2f} "
                    f"peak_reserved_mib={torch.cuda.max_memory_reserved(self.device) / mib:.2f}",
                    flush=True,
                )

            if self.rank == 0:
                lr = self.lr_scheduler.get_last_lr()[0]
                if bool(_cfg_get(self.cfg, "metrics_jsonl", False)):
                    with (self.save_root / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps({
                            "step": self.step + 1, "loss": mean_total,
                            "action_loss": mean_action, "future_loss": mean_compact_future,
                            "grad_norm": float(total_norm), "ema_decay": ema_decay, "lr": lr,
                        }) + "\n")
                pbar.update(1)
                postfix = {
                    "loss": f"{mean_total:.4f}",
                    "action": f"{mean_action:.4f}",
                    "compact": f"{mean_compact_future:.4f}",
                    "grad": f"{float(total_norm):.2f}",
                    "ema": f"{ema_decay:.5f}",
                    "lr": f"{lr:.2e}",
                }
                pbar.set_postfix(**postfix)

            self.step += 1
            if self.val_dataset is not None and self.val_eval_interval > 0 and self.step % self.val_eval_interval == 0:
                val_metrics = self._evaluate_once()
                if val_metrics is not None:
                    self._maybe_save_best_val_checkpoint(val_metrics)
                    self._maybe_save_best_action_checkpoint(val_metrics)
                if val_metrics is not None and self.rank == 0:
                    self.logger.info(
                        "Validation step=%d total=%.4f action=%.4f compact=%.4f",
                        self.step,
                        val_metrics["val/loss"],
                        val_metrics["val/action"],
                        val_metrics["val/compact_future"],
                    )
            if self.step % gc_interval == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            saved_this_step = False
            checkpoint_disabled = bool(_cfg_get(self.cfg, "disable_checkpoint_saving", False))
            if not checkpoint_disabled and self.step % save_interval == 0:
                self._save_checkpoint()
                saved_this_step = True
            in_dense_save_window = (
                dense_save_last_steps > 0 and self.step >= max(num_steps - dense_save_last_steps, 0)
            )
            if (
                in_dense_save_window
                and self.step % dense_save_interval == 0
                and not saved_this_step
            ):
                if not checkpoint_disabled:
                    self._save_checkpoint()
                saved_this_step = True
            if not saved_this_step:
                for start_step, end_step, interval in dense_save_windows:
                    if start_step <= self.step <= end_step and self.step % interval == 0:
                        if not checkpoint_disabled:
                            self._save_checkpoint()
                        saved_this_step = True
                        break
            if self.step == num_steps:
                if not checkpoint_disabled:
                    self._save_checkpoint()
        pbar.close()
        self.logger.info("Training completed (step=%d, epoch=%d)", self.step, current_epoch)

    def close(self):
        self._probe_watchdog_stop.set()
        if self._probe_watchdog_thread is not None:
            self._probe_watchdog_thread.join(timeout=1.0)


def run(args):
    cfg = copy.deepcopy(VA_CONFIGS[args.config_name])
    _set_cfg(cfg, "config_key", args.config_name)
    if args.save_root is not None:
        _set_cfg(cfg, "save_root", args.save_root)
    if args.run_name is not None:
        _set_cfg(cfg, "run_name", args.run_name)
    if args.distributed_backend is not None:
        _set_cfg(cfg, "distributed_backend", args.distributed_backend)
    dataset_repos = _parse_cli_list(args.dataset_repos)
    if dataset_repos is not None:
        _set_cfg(cfg, "dataset_repo_allowlist", dataset_repos)
        print(f"[dataset-repos] selected={dataset_repos}")
    if args.dataset_variant is not None:
        _set_cfg(cfg, "dataset_variant", args.dataset_variant)
        print(f"[dataset-variant] selected={args.dataset_variant}")
    if args.abs_action_downsample_factor is not None:
        if args.abs_action_downsample_factor < 1.0 or not args.abs_action_downsample_factor.is_integer():
            raise ValueError("--abs-action-downsample-factor must be an integer >= 1.0")
        _set_cfg(cfg, "abs_action_downsample_factor", args.abs_action_downsample_factor)
        print(f"[abs-action-downsample] factor={args.abs_action_downsample_factor:g}")
    task_names = _parse_cli_list(args.task_names)
    if task_names is not None:
        _set_cfg(cfg, "task_allowlist", task_names)
        print(f"[task-names] selected={task_names}")
    if args.teacher_latent_norm is not None:
        _set_cfg(cfg, "teacher_latent_norm_enabled", bool(args.teacher_latent_norm))
        print(f"[teacher-latent-norm] enabled={bool(args.teacher_latent_norm)}")
    prepare_training_norm(cfg)
    _require_compact_training_cfg(cfg)
    enable_future_loss = _resolve_enable_future_loss(cfg)
    _set_cfg(cfg, "enable_future_loss", enable_future_loss)
    _set_cfg(cfg, "enable_compact_future", enable_future_loss)
    print(
        f"[future-loss] enabled={enable_future_loss} "
        f"lambda_compact_future={float(_cfg_get(cfg, 'lambda_compact_future', 0.0)):.4f}"
    )

    trainer = Trainer(cfg)
    try:
        with track_training(trainer):
            trainer.train()
    finally:
        trainer.close()
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description="Train compact MoT on fixed semantic chunks")
    parser.add_argument("--config-name", type=str, required=True, help="Config name from VA_CONFIGS")
    parser.add_argument("--save-root", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None, help="Subdirectory name under save-root; auto-generated with timestamp if omitted")
    parser.add_argument("--distributed-backend", type=str, choices=["fsdp2", "fsdp", "ddp"], default=None)
    parser.add_argument(
        "--dataset-repos",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Optional dataset repo/suite filter for training while keeping dataset_path at the shared root. "
            "Accepts space- or comma-separated names like 'libero_10 libero_spatial' or "
            "'libero_10,libero_spatial'. Matches both short suite names and full repo directory names."
        ),
    )
    parser.add_argument(
        "--dataset-variant",
        type=str,
        choices=["mix", "clean", "randomized"],
        default=None,
        help="Optional dataset variant filter for multi-level roots like task/aloha-agilex_{clean_50,randomized_500}.",
    )
    parser.add_argument(
        "--abs-action-downsample-factor",
        type=float,
        default=None,
        help=(
            "Temporal stride for absolute-qpos and absolute-EEF data; "
            "1.0 uses every 30 Hz frame, 2.0 uses phase-0 frames/actions 0,2,4,... (15 Hz)."
        ),
    )
    parser.add_argument(
        "--task-names",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Optional task-name filter applied at episode construction time. "
            "Accepts space- or comma-separated names like 'blocks_ranking_rgb blocks_ranking_size' or "
            "'blocks_ranking_rgb,blocks_ranking_size'. Matching is exact after prompt cleaning, with slug aliases."
        ),
    )
    teacher_latent_norm_group = parser.add_mutually_exclusive_group()
    teacher_latent_norm_group.add_argument(
        "--teacher-latent-norm",
        dest="teacher_latent_norm",
        action="store_true",
        help="Enable teacher latent spatial normalization during training, overriding the config default.",
    )
    teacher_latent_norm_group.add_argument(
        "--no-teacher-latent-norm",
        dest="teacher_latent_norm",
        action="store_false",
        help="Skip teacher latent spatial normalization during training, overriding the config default.",
    )
    parser.set_defaults(teacher_latent_norm=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
