"""Restore a trainer checkpoint or a published Copper-Policy export for inference."""
from pathlib import Path
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def configure_policy(cfg, payload, *, views, action_dim):
    if (int(cfg.num_views), int(cfg.action_dim)) != (views, action_dim):
        raise ValueError(f"Expected a policy with {views} views and {action_dim} action dimensions")
    # The public export uses a Hub identifier. Local training may record an
    # absolute path on a different machine. Both use the same DINO architecture.
    cfg.current_spatial_dino_model_name_or_path = str(ROOT / "pretrained_weights/dinov2-with-registers-large")
    cfg.pretrain_video_backbone = ""
    norm = (payload.get("config_overrides") or {}).get("checkpoint_normalization")
    if not isinstance(norm, dict):
        raise ValueError("Missing checkpoint_normalization. Use a self-contained policy checkpoint.")
    cfg.checkpoint_normalization = norm
    spatial = norm.get("dino_spatial")
    if not isinstance(spatial, dict) or "enabled" not in spatial:
        raise ValueError("Missing visual normalization in checkpoint")
    cfg.teacher_latent_norm_enabled = bool(spatial["enabled"])
    cfg.dino_spatial_mean = spatial.get("mean")
    cfg.dino_spatial_global_scale = float(spatial.get("global_scale", 0.0))
    if cfg.teacher_latent_norm_enabled and (
        len(cfg.dino_spatial_mean or []) != cfg.teacher_dim
        or not all(math.isfinite(v) for v in cfg.dino_spatial_mean)
        or not math.isfinite(cfg.dino_spatial_global_scale)
        or cfg.dino_spatial_global_scale <= 0
    ):
        raise ValueError("Missing or invalid visual normalization in checkpoint")
    if "pixel" in norm:
        cfg.pixel_normalize_to_neg1_pos1 = bool(norm["pixel"]["normalize_to_neg1_pos1"])


def checkpoint_stats(cfg, name):
    """Never fall back to statistics from a local training directory."""
    stats = (getattr(cfg, "checkpoint_normalization", None) or {}).get(name)
    dim = cfg.action_dim if name == "action" else cfg.proprio_dim
    if not isinstance(stats, dict) or stats.get("mode") not in {"z-score", "min/max", "q01/q99"}:
        raise ValueError(f"Missing or invalid {name} normalization in checkpoint")
    for field in ("center", "scale"):
        values = np.asarray(stats.get(field), dtype=np.float32)
        if values.shape != (dim,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name} {field} in checkpoint, expected {dim} finite values")
    return stats


def load_policy_weights(model, payload):
    state = payload["state_dict"].copy()
    buffers = dict(model.named_buffers())
    # The constructor used checkpoint_normalization. Older trainer checkpoints
    # also store rounded copies in state_dict. Keep one source for both formats.
    for name in ("_dino_spatial_mean", "_dino_spatial_scale"):
        state[name] = buffers[name]
    if payload.get("format_version") == 1:
        for name in ("current_spatial_dino_encoder.imagenet_mean",
                     "current_spatial_dino_encoder.imagenet_std"):
            if name in buffers:
                state.setdefault(name, buffers[name])
    model.load_state_dict(state, strict=True)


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


def build_action_denormalizer(cfg, clip_norm: float | None = 5.0):
    embedded = checkpoint_stats(cfg, "action")
    mode = str(embedded["mode"]).lower()
    center = np.asarray(embedded["center"], dtype=np.float32)
    scale = np.asarray(embedded["scale"], dtype=np.float32)
    zscore_exclude_dims = tuple(int(x) for x in embedded.get("zscore_exclude_dims", ()))

    affine_scale, affine_offset = _build_action_affine_params(mode, center, scale)

    def denormalize(action_norm: np.ndarray) -> np.ndarray:
        if clip_norm is not None:
            action_norm = np.clip(action_norm, -float(clip_norm), float(clip_norm))
        physical = (action_norm - affine_offset) / affine_scale
        if mode == "z-score" and zscore_exclude_dims:
            physical[..., list(zscore_exclude_dims)] = action_norm[..., list(zscore_exclude_dims)]
        return physical

    return denormalize
