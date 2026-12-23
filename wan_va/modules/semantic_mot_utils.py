from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from .semantic_mot_model import SemanticFastWAM, SemanticMoTConfig
from .semantic_mot_presets import PRESET_REGISTRY
from .compact_semantic_mot_model import CompactSemanticFastWAM

logger = logging.getLogger(__name__)


def _cfg_get(cfg: Any, key: str) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, None)
    return getattr(cfg, key, None)


def _cfg_require(cfg: Any, key: str) -> Any:
    value = _cfg_get(cfg, key)
    if value is None:
        raise KeyError(f"Missing required config key: {key}")
    return value


def _cfg_get_int_tuple(cfg: Any, key: str) -> Optional[tuple[int, ...]]:
    raw = _cfg_get(cfg, key)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw)
    return (int(raw),)


def _normalize_per_view_image_sizes(cfg_like: Any) -> tuple[tuple[int, int], ...]:
    raw_sizes = _cfg_get(cfg_like, "per_view_image_sizes")
    num_views = int(_cfg_require(cfg_like, "num_views"))
    if raw_sizes is None:
        image_h, image_w = tuple(_cfg_require(cfg_like, "per_view_image_size"))
        return tuple((int(image_h), int(image_w)) for _ in range(num_views))
    view_sizes = tuple((int(h), int(w)) for h, w in raw_sizes)
    if len(view_sizes) != num_views:
        raise ValueError(
            "per_view_image_sizes must provide one (H,W) pair per view, "
            f"got {len(view_sizes)} for num_views={num_views}"
        )
    return view_sizes


def _load_wan_backbone_state_dict(path: str | os.PathLike[str]) -> Dict[str, torch.Tensor]:
    ckpt_path = Path(path)
    index_path: Optional[Path] = None
    if ckpt_path.is_dir():
        safetensors_path = ckpt_path / "diffusion_pytorch_model.safetensors"
        safetensors_index_path = ckpt_path / "diffusion_pytorch_model.safetensors.index.json"
        torch_path = ckpt_path / "diffusion_pytorch_model.bin"
        if safetensors_path.exists():
            ckpt_path = safetensors_path
        elif safetensors_index_path.exists():
            index_path = safetensors_index_path
        elif torch_path.exists():
            ckpt_path = torch_path
        else:
            raise FileNotFoundError(
                f"No WAN transformer weights found in {ckpt_path}; expected "
                "diffusion_pytorch_model.safetensors, "
                "diffusion_pytorch_model.safetensors.index.json, or "
                "diffusion_pytorch_model.bin"
            )

    if index_path is not None:
        try:
            from safetensors.torch import load_file as safetensors_load_file
        except ImportError as exc:
            raise ImportError("Loading .safetensors WAN weights requires the safetensors package") from exc
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"Invalid safetensors index file, missing weight_map: {index_path}")
        state = {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = index_path.parent / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing safetensors shard referenced by {index_path}: {shard_path}")
            state.update(safetensors_load_file(str(shard_path), device="cpu"))
    elif ckpt_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file as safetensors_load_file
        except ImportError as exc:
            raise ImportError("Loading .safetensors WAN weights requires the safetensors package") from exc
        state = safetensors_load_file(str(ckpt_path), device="cpu")
    else:
        payload = torch.load(ckpt_path, map_location="cpu")
        if isinstance(payload, dict):
            state = payload.get("state_dict", payload.get("model", payload.get("module", payload)))
        else:
            raise TypeError(f"Unsupported checkpoint payload type: {type(payload)}")

    out: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        norm_key = key
        for prefix in ("module.", "model.", "transformer.", "diffusion_model."):
            if norm_key.startswith(prefix):
                norm_key = norm_key[len(prefix):]
        out[norm_key] = value.detach().cpu()
    return out


def _resize_1d_tensor(src: torch.Tensor, target_shape) -> torch.Tensor:
    dst_numel = math.prod(target_shape)
    src_flat = src.detach().float().reshape(1, 1, -1)
    dst_flat = F.interpolate(src_flat, size=dst_numel, mode="linear", align_corners=False)
    return dst_flat.reshape(target_shape).to(dtype=src.dtype)


def _resize_linear_weight(src: torch.Tensor, target_shape) -> torch.Tensor:
    if src.ndim != 2:
        return _resize_1d_tensor(src, target_shape)
    src_4d = src.detach().float()[None, None, :, :]
    dst_4d = F.interpolate(src_4d, size=target_shape, mode="bilinear", align_corners=False)
    return dst_4d[0, 0].to(dtype=src.dtype)


def _copy_if_compatible(
    src_state: Dict[str, torch.Tensor],
    dst_state: Dict[str, torch.Tensor],
    src_keys: tuple[str, ...],
    dst_key: str,
    scale: float = 1.0,
) -> bool:
    if dst_key not in dst_state:
        return False
    dst = dst_state[dst_key]
    for src_key in src_keys:
        src = src_state.get(src_key)
        if src is not None and src.shape == dst.shape:
            dst_state[dst_key] = src.to(dtype=dst.dtype).clone() * scale
            return True
    return False


def _copy_or_interpolate(
    src_state: Dict[str, torch.Tensor],
    dst_state: Dict[str, torch.Tensor],
    src_keys: tuple[str, ...],
    dst_key: str,
    scale: float = 1.0,
) -> bool:
    if dst_key not in dst_state:
        return False
    dst = dst_state[dst_key]
    for src_key in src_keys:
        src = src_state.get(src_key)
        if src is None:
            continue
        if src.shape == dst.shape:
            mapped = src.clone()
        elif src.ndim == 2 and dst.ndim == 2:
            mapped = _resize_linear_weight(src, dst.shape)
        else:
            mapped = _resize_1d_tensor(src, dst.shape)
        dst_state[dst_key] = mapped.to(dtype=dst.dtype) * scale
        return True
    return False


def _wan_block_key(block_idx: int, *suffixes: str) -> tuple[str, ...]:
    return tuple(f"blocks.{block_idx}.{suffix}" for suffix in suffixes)


def pretrain_video_backbone_from_wan(
    model: SemanticFastWAM,
    path: str | os.PathLike[str],
    *,
    init_action: bool = True,
    interpolate_action: bool = True,
    init_cross_attn: bool = True,
    init_ffn: bool = True,
) -> Dict[str, int]:
    """Initialize SemanticFastWAM expert blocks from a WAN video backbone.

    The semantic model consumes DINO tokens, so WAN patch embeddings and output
    heads are intentionally not mapped. The transferable part is the DiT
    backbone: attention, FFN, modulation, and matching text/time projections.
    FFN and cross-attention can be disabled when using a smaller semantic
    backbone where those tensors would only be heavily interpolated.
    """
    wan_state = _load_wan_backbone_state_dict(path)
    dst_state = model.state_dict()
    stats = {"exact": 0, "interp": 0, "attempted": 0}

    def link_exact(src_keys: tuple[str, ...], dst_key: str, scale: float = 1.0):
        stats["attempted"] += 1
        if _copy_if_compatible(wan_state, dst_state, src_keys, dst_key, scale=scale):
            stats["exact"] += 1

    def link_interp(src_keys: tuple[str, ...], dst_key: str, scale: float = 1.0):
        stats["attempted"] += 1
        if _copy_or_interpolate(wan_state, dst_state, src_keys, dst_key, scale=scale):
            stats["interp"] += 1

    def linear_input_scale(src_keys: tuple[str, ...], dst_key: str) -> float:
        dst = dst_state.get(dst_key)
        if dst is None or dst.ndim != 2:
            return 1.0
        for src_key in src_keys:
            src = wan_state.get(src_key)
            if src is not None and src.ndim == 2 and dst.shape[1] > 0:
                return math.sqrt(float(src.shape[1]) / float(dst.shape[1]))
        return 1.0

    def link_linear_pair(src_w: tuple[str, ...], src_b: tuple[str, ...], dst_w: str, dst_b: str):
        scale = linear_input_scale(src_w, dst_w)
        link_interp(src_w, dst_w, scale=scale)
        link_interp(src_b, dst_b, scale=1.0)

    # Text/context and time MLPs. The first WAN time embedding consumes a
    # different sinusoidal basis in many checkpoints, so keep it exact-only.
    link_linear_pair(
        ("text_embedding.0.weight", "condition_embedder.text_embedder.linear_1.weight"),
        ("text_embedding.0.bias", "condition_embedder.text_embedder.linear_1.bias"),
        "video_context_proj.0.weight",
        "video_context_proj.0.bias",
    )
    link_linear_pair(
        ("text_embedding.2.weight", "condition_embedder.text_embedder.linear_2.weight"),
        ("text_embedding.2.bias", "condition_embedder.text_embedder.linear_2.bias"),
        "video_context_proj.2.weight",
        "video_context_proj.2.bias",
    )
    link_exact(("time_embedding.0.weight", "condition_embedder.time_embedder.linear_1.weight"), "video_time_mlp.0.weight")
    link_exact(("time_embedding.0.bias", "condition_embedder.time_embedder.linear_1.bias"), "video_time_mlp.0.bias")
    link_linear_pair(
        ("time_projection.1.weight", "condition_embedder.time_proj.weight"),
        ("time_projection.1.bias", "condition_embedder.time_proj.bias"),
        "video_time_mlp.2.weight",
        "video_time_mlp.2.bias",
    )
    if init_action:
        link_linear_pair(
            ("text_embedding.0.weight", "condition_embedder.text_embedder.linear_1.weight"),
            ("text_embedding.0.bias", "condition_embedder.text_embedder.linear_1.bias"),
            "action_context_proj.0.weight",
            "action_context_proj.0.bias",
        )
        link_linear_pair(
            ("text_embedding.2.weight", "condition_embedder.text_embedder.linear_2.weight"),
            ("text_embedding.2.bias", "condition_embedder.text_embedder.linear_2.bias"),
            "action_context_proj.2.weight",
            "action_context_proj.2.bias",
        )
        link_exact(("time_embedding.0.weight", "condition_embedder.time_embedder.linear_1.weight"), "action_time_mlp.0.weight")
        link_exact(("time_embedding.0.bias", "condition_embedder.time_embedder.linear_1.bias"), "action_time_mlp.0.bias")
        link_linear_pair(
            ("time_projection.1.weight", "condition_embedder.time_proj.weight"),
            ("time_projection.1.bias", "condition_embedder.time_proj.bias"),
            "action_time_mlp.2.weight",
            "action_time_mlp.2.bias",
        )

    num_layers = int(model.mot.num_layers)

    for idx in range(num_layers):
        src_aliases = {
            "self_q_w": _wan_block_key(idx, "self_attn.q.weight", "attn1.to_q.weight"),
            "self_q_b": _wan_block_key(idx, "self_attn.q.bias", "attn1.to_q.bias"),
            "self_k_w": _wan_block_key(idx, "self_attn.k.weight", "attn1.to_k.weight"),
            "self_k_b": _wan_block_key(idx, "self_attn.k.bias", "attn1.to_k.bias"),
            "self_v_w": _wan_block_key(idx, "self_attn.v.weight", "attn1.to_v.weight"),
            "self_v_b": _wan_block_key(idx, "self_attn.v.bias", "attn1.to_v.bias"),
            "self_o_w": _wan_block_key(idx, "self_attn.o.weight", "attn1.to_out.0.weight"),
            "self_o_b": _wan_block_key(idx, "self_attn.o.bias", "attn1.to_out.0.bias"),
            "self_nq_w": _wan_block_key(idx, "self_attn.norm_q.weight", "attn1.norm_q.weight"),
            "self_nk_w": _wan_block_key(idx, "self_attn.norm_k.weight", "attn1.norm_k.weight"),
            "cross_q_w": _wan_block_key(idx, "cross_attn.q.weight", "attn2.to_q.weight"),
            "cross_q_b": _wan_block_key(idx, "cross_attn.q.bias", "attn2.to_q.bias"),
            "cross_k_w": _wan_block_key(idx, "cross_attn.k.weight", "attn2.to_k.weight"),
            "cross_k_b": _wan_block_key(idx, "cross_attn.k.bias", "attn2.to_k.bias"),
            "cross_v_w": _wan_block_key(idx, "cross_attn.v.weight", "attn2.to_v.weight"),
            "cross_v_b": _wan_block_key(idx, "cross_attn.v.bias", "attn2.to_v.bias"),
            "cross_o_w": _wan_block_key(idx, "cross_attn.o.weight", "attn2.to_out.0.weight"),
            "cross_o_b": _wan_block_key(idx, "cross_attn.o.bias", "attn2.to_out.0.bias"),
            "cross_nq_w": _wan_block_key(idx, "cross_attn.norm_q.weight", "attn2.norm_q.weight"),
            "cross_nk_w": _wan_block_key(idx, "cross_attn.norm_k.weight", "attn2.norm_k.weight"),
            "ffn0_w": _wan_block_key(idx, "ffn.0.weight", "ffn.net.0.proj.weight"),
            "ffn0_b": _wan_block_key(idx, "ffn.0.bias", "ffn.net.0.proj.bias"),
            "ffn2_w": _wan_block_key(idx, "ffn.2.weight", "ffn.net.2.weight"),
            "ffn2_b": _wan_block_key(idx, "ffn.2.bias", "ffn.net.2.bias"),
            "mod": _wan_block_key(idx, "modulation", "scale_shift_table"),
        }

        video_prefix = f"mot.experts.video.blocks.{idx}"
        video_linear_pairs = [
            ("self_q_w", "self_q_b", "self_attn.q.weight", "self_attn.q.bias"),
            ("self_k_w", "self_k_b", "self_attn.k.weight", "self_attn.k.bias"),
            ("self_v_w", "self_v_b", "self_attn.v.weight", "self_attn.v.bias"),
            ("self_o_w", "self_o_b", "self_attn.o.weight", "self_attn.o.bias"),
        ]
        if init_cross_attn:
            video_linear_pairs.extend([
                ("cross_q_w", "cross_q_b", "cross_attn.q.weight", "cross_attn.q.bias"),
                ("cross_k_w", "cross_k_b", "cross_attn.k.weight", "cross_attn.k.bias"),
                ("cross_v_w", "cross_v_b", "cross_attn.v.weight", "cross_attn.v.bias"),
                ("cross_o_w", "cross_o_b", "cross_attn.o.weight", "cross_attn.o.bias"),
            ])
        if init_ffn:
            video_linear_pairs.extend([
                ("ffn0_w", "ffn0_b", "ffn.net.0.weight", "ffn.net.0.bias"),
                ("ffn2_w", "ffn2_b", "ffn.net.3.weight", "ffn.net.3.bias"),
            ])
        for weight_name, bias_name, dst_weight, dst_bias in video_linear_pairs:
            link_linear_pair(
                src_aliases[weight_name],
                src_aliases[bias_name],
                f"{video_prefix}.{dst_weight}",
                f"{video_prefix}.{dst_bias}",
            )
        video_scalar_pairs = [
            ("self_nq_w", "self_attn.norm_q.weight"),
            ("self_nk_w", "self_attn.norm_k.weight"),
            ("mod", "modulation"),
        ]
        if init_cross_attn:
            video_scalar_pairs.extend([
                ("cross_nq_w", "cross_attn.norm_q.weight"),
                ("cross_nk_w", "cross_attn.norm_k.weight"),
            ])
        for name, dst_suffix in video_scalar_pairs:
            link_interp(src_aliases[name], f"{video_prefix}.{dst_suffix}", scale=1.0)

        if init_action:
            action_prefix = f"mot.experts.action.blocks.{idx}"
            action_link = link_interp if interpolate_action else link_exact
            action_linear_pairs = [
                ("self_q_w", "self_q_b", "self_attn.q.weight", "self_attn.q.bias"),
                ("self_k_w", "self_k_b", "self_attn.k.weight", "self_attn.k.bias"),
                ("self_v_w", "self_v_b", "self_attn.v.weight", "self_attn.v.bias"),
                ("self_o_w", "self_o_b", "self_attn.o.weight", "self_attn.o.bias"),
            ]
            if init_cross_attn:
                action_linear_pairs.extend([
                    ("cross_q_w", "cross_q_b", "cross_attn.q.weight", "cross_attn.q.bias"),
                    ("cross_k_w", "cross_k_b", "cross_attn.k.weight", "cross_attn.k.bias"),
                    ("cross_v_w", "cross_v_b", "cross_attn.v.weight", "cross_attn.v.bias"),
                    ("cross_o_w", "cross_o_b", "cross_attn.o.weight", "cross_attn.o.bias"),
                ])
            if init_ffn:
                action_linear_pairs.extend([
                    ("ffn0_w", "ffn0_b", "ffn.net.0.weight", "ffn.net.0.bias"),
                    ("ffn2_w", "ffn2_b", "ffn.net.3.weight", "ffn.net.3.bias"),
                ])
            for weight_name, bias_name, dst_weight, dst_bias in action_linear_pairs:
                dst_weight_key = f"{action_prefix}.{dst_weight}"
                scale = linear_input_scale(src_aliases[weight_name], dst_weight_key)
                action_link(src_aliases[weight_name], dst_weight_key, scale=scale)
                action_link(src_aliases[bias_name], f"{action_prefix}.{dst_bias}", scale=1.0)
            action_scalar_pairs = [
                ("self_nq_w", "self_attn.norm_q.weight"),
                ("self_nk_w", "self_attn.norm_k.weight"),
                ("mod", "modulation"),
            ]
            if init_cross_attn:
                action_scalar_pairs.extend([
                    ("cross_nq_w", "cross_attn.norm_q.weight"),
                    ("cross_nk_w", "cross_attn.norm_k.weight"),
                ])
            for name, dst_suffix in action_scalar_pairs:
                action_link(src_aliases[name], f"{action_prefix}.{dst_suffix}", scale=1.0)

    missing, unexpected = model.load_state_dict(dst_state, strict=False)
    stats["missing"] = len(missing)
    stats["unexpected"] = len(unexpected)
    return stats


def build_semantic_mot_config(cfg_like: Any) -> SemanticMoTConfig:
    compact_latent_enabled = bool(_cfg_get(cfg_like, "compact_latent_enabled") or False)
    if not compact_latent_enabled:
        raise ValueError(
            "Legacy dense/cls semantic model construction is disabled. "
            "Set compact_latent_enabled=True and use the compact model path."
        )
    future_loss_enabled_cfg = _cfg_get(cfg_like, "enable_future_loss")
    if future_loss_enabled_cfg is None:
        future_loss_enabled = bool(_cfg_get(cfg_like, "enable_compact_future") is not False)
    else:
        future_loss_enabled = bool(future_loss_enabled_cfg)
    per_view_image_sizes = _normalize_per_view_image_sizes(cfg_like)
    per_view_image_size = tuple(per_view_image_sizes[0])
    image_patch_size = _cfg_require(cfg_like, "image_patch_size")
    if isinstance(image_patch_size, (tuple, list)):
        raise TypeError(
            f"image_patch_size must be a scalar integer for the semantic model, got {image_patch_size}"
        )

    config = SemanticMoTConfig(
        per_view_image_size=per_view_image_size,
        per_view_image_sizes=per_view_image_sizes,
        num_views=int(_cfg_require(cfg_like, "num_views")),
        image_patch_size=int(image_patch_size),
        teacher_dim=int(_cfg_require(cfg_like, "teacher_dim")),
        text_dim=int(_cfg_require(cfg_like, "text_dim")),
        action_dim=int(_cfg_require(cfg_like, "action_dim")),
        used_action_channel_ids=(
            tuple(int(i) for i in _cfg_get(cfg_like, "used_action_channel_ids"))
            if _cfg_get(cfg_like, "used_action_channel_ids") is not None
            else None
        ),
        action_per_frame=int(_cfg_require(cfg_like, "action_per_frame")),
        future_blocks=int(_cfg_require(cfg_like, "future_blocks")),
        model_size=str(_cfg_require(cfg_like, "model_size")),
        enable_future_dense=False,
        enable_future_cls=False,
        keep_registers=bool(_cfg_require(cfg_like, "keep_registers")),
        compute_register_loss=bool(_cfg_require(cfg_like, "compute_register_loss")),
        lambda_action=float(_cfg_require(cfg_like, "lambda_action")),
        lambda_dense=0.0,
        lambda_cls=0.0,
        dropout=float(_cfg_require(cfg_like, "dropout")),
        eps=float(_cfg_require(cfg_like, "eps")),
        flow_eps=float(_cfg_require(cfg_like, "flow_eps")),
        flow_logit_normal_std=float(_cfg_require(cfg_like, "flow_logit_normal_std")),
        use_gradient_checkpointing=bool(_cfg_require(cfg_like, "use_gradient_checkpointing")),
        gradient_checkpointing_interval=int(_cfg_get(cfg_like, "gradient_checkpointing_interval") or 1),
        enable_fp32_modules=bool(_cfg_get(cfg_like, "enable_fp32_modules") is not False),
        future_pool_size=int(_cfg_get(cfg_like, "future_pool_size") or 1),
        future_semantic_steps=_cfg_get(cfg_like, "future_semantic_steps"),
        action_frame_ratio=_cfg_get(cfg_like, "action_frame_ratio"),
        rtc_training_max_delay=int(_cfg_get(cfg_like, "rtc_training_max_delay") or 0),
        rtc_training_delay_min=int(_cfg_get(cfg_like, "rtc_training_delay_min") or 0),
        hidden_dim=_cfg_get(cfg_like, "hidden_dim"),
        num_layers=_cfg_get(cfg_like, "num_layers"),
        num_heads=_cfg_get(cfg_like, "num_heads"),
        head_dim=_cfg_get(cfg_like, "head_dim"),
        mlp_ratio=_cfg_get(cfg_like, "mlp_ratio"),
        num_register_tokens=_cfg_get(cfg_like, "num_register_tokens"),
        dino_spatial_mean=(
            tuple(float(v) for v in _cfg_get(cfg_like, "dino_spatial_mean"))
            if _cfg_get(cfg_like, "dino_spatial_mean") is not None
            else None
        ),
        dino_spatial_global_scale=_cfg_get(cfg_like, "dino_spatial_global_scale"),
        teacher_latent_norm_enabled=bool(_cfg_get(cfg_like, "teacher_latent_norm_enabled") is not False),
        action_hidden_dim=_cfg_get(cfg_like, "action_hidden_dim"),
        proprio_dim=(
            _cfg_get(cfg_like, "proprio_dim")
            if bool(_cfg_get(cfg_like, "use_proprio")) and _cfg_get(cfg_like, "proprio_dim") is not None
            else 0
        ),
        proprio_dropout_prob=float(_cfg_get(cfg_like, "proprio_dropout_prob") or 0.0),
        video_context_uses_proprio=bool(_cfg_get(cfg_like, "video_context_uses_proprio") or False),
        use_view_embed=(
            bool(_cfg_get(cfg_like, "use_view_embed"))
            if _cfg_get(cfg_like, "use_view_embed") is not None
            else True
        ),
        view_rope_layout=str(_cfg_get(cfg_like, "view_rope_layout") or "horizontal"),
        compact_view_rope_layout=_cfg_get(cfg_like, "compact_view_rope_layout"),
        # Compact latent config
        compact_latent_enabled=True,
        compact_encoder_type=str(_cfg_get(cfg_like, "compact_encoder_type") or "vjepa"),
        compact_encoder_dim=int(_cfg_get(cfg_like, "compact_encoder_dim") or 1024),
        compact_use_cached=bool(_cfg_get(cfg_like, "compact_use_cached") is not False),
        compact_dim=int(_cfg_get(cfg_like, "compact_dim") or 384),
        compact_depth=int(_cfg_get(cfg_like, "compact_depth") or 2),
        compact_num_heads=int(_cfg_get(cfg_like, "compact_num_heads") or 6),
        compact_head_dim=int(_cfg_get(cfg_like, "compact_head_dim") or 64),
        compact_mlp_ratio=float(_cfg_get(cfg_like, "compact_mlp_ratio") or 4.0),
        compact_dropout=float(_cfg_get(cfg_like, "compact_dropout") or 0.0),
        compact_norm_output=bool(_cfg_get(cfg_like, "compact_norm_output") is not False),
        compact_spatial_band_rows=int(_cfg_get(cfg_like, "compact_spatial_band_rows") or 2),
        compact_spatial_band_cols=int(_cfg_get(cfg_like, "compact_spatial_band_cols") or 2),
        compact_conditioning_dim=_cfg_get(cfg_like, "compact_conditioning_dim"),
        compact_use_ema=bool(_cfg_get(cfg_like, "compact_use_ema") is not False) and future_loss_enabled,
        compact_ema_decay=float(_cfg_get(cfg_like, "compact_ema_decay") or 0.996),
        compact_ema_update_every=int(_cfg_get(cfg_like, "compact_ema_update_every") or 1),
        enable_future_loss=future_loss_enabled,
        enable_compact_future=future_loss_enabled,
        lambda_compact_future=float(_cfg_get(cfg_like, "lambda_compact_future") or 0.1),
        compact_detach_future_target=bool(_cfg_get(cfg_like, "compact_detach_future_target") is not False),
        compact_detach_now_encoder=bool(_cfg_get(cfg_like, "compact_detach_now_encoder") is not False),
        compact_action_uses_all_tokens=bool(_cfg_get(cfg_like, "compact_action_uses_all_tokens") is not False),
        compact_future_uses_core_tokens=bool(_cfg_get(cfg_like, "compact_future_uses_core_tokens") is not False),
        compact_future_target_pool_mode=str(
            _cfg_get(cfg_like, "compact_future_target_pool_mode") or "mean"
        ),
        default_joint_future_denoising=_cfg_get(cfg_like, "default_joint_future_denoising"),
        action_attends_future_video=_cfg_get(cfg_like, "action_attends_future_video"),
        future_video_attends_current_spatial=bool(
            _cfg_get(cfg_like, "future_video_attends_current_spatial") or False
        ),
        grid_sampler_num_tokens=int(_cfg_get(cfg_like, "grid_sampler_num_tokens") or 16),
        grid_sampler_num_tokens_per_view=_cfg_get_int_tuple(cfg_like, "grid_sampler_num_tokens_per_view"),
        grid_sampler_global_canvas=bool(_cfg_get(cfg_like, "grid_sampler_global_canvas") or False),
        grid_sampler_share_coord_head=bool(_cfg_get(cfg_like, "grid_sampler_share_coord_head") or False),
        grid_sampler_coord_embed=bool(_cfg_get(cfg_like, "grid_sampler_coord_embed") is not False),
        current_spatial_dino_model_name_or_path=str(
            _cfg_get(cfg_like, "current_spatial_dino_model_name_or_path")
            or "facebook/dinov2-with-registers-large"
        ),
        legacy_batched_view_dino_encoder=bool(_cfg_get(cfg_like, "legacy_batched_view_dino_encoder") or False),
    )
    return config.resolved()


def describe_model_sizes() -> Dict[str, Dict[str, Any]]:
    return {
        name: {
            "approx_params_m": preset.approx_params_m,
            "hidden_dim": preset.hidden_dim,
            "num_layers": preset.num_layers,
            "num_heads": preset.num_heads,
            "head_dim": preset.head_dim,
            "mlp_ratio": preset.mlp_ratio,
            "num_register_tokens": preset.num_register_tokens,
        }
        for name, preset in PRESET_REGISTRY.items()
    }


def build_semantic_mot_model(
    cfg_like: Any,
    device: Optional[str | torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[SemanticFastWAM, SemanticMoTConfig]:
    config = build_semantic_mot_config(cfg_like)
    model = CompactSemanticFastWAM(config)
    pretrain_video_backbone = _cfg_get(cfg_like, "pretrain_video_backbone")
    if pretrain_video_backbone:
        stats = pretrain_video_backbone_from_wan(
            model,
            pretrain_video_backbone,
            init_action=bool(_cfg_get(cfg_like, "pretrain_video_backbone_init_action") is not False),
            interpolate_action=bool(_cfg_get(cfg_like, "pretrain_video_backbone_interpolate_action") is not False),
            init_cross_attn=bool(_cfg_get(cfg_like, "pretrain_video_backbone_init_cross_attn") is not False),
            init_ffn=bool(_cfg_get(cfg_like, "pretrain_video_backbone_init_ffn") is not False),
        )
        logger.info(
            "Initialized CompactSemanticFastWAM from WAN backbone %s: exact=%d interp=%d attempted=%d missing=%d unexpected=%d",
            pretrain_video_backbone,
            stats["exact"],
            stats["interp"],
            stats["attempted"],
            stats["missing"],
            stats["unexpected"],
        )
    if dtype is not None:
        model = model.to(dtype=dtype)
    if device is not None:
        model = model.to(device=device)
    if hasattr(model, "apply_precision_policy"):
        model.apply_precision_policy()
    return model, config


def save_semantic_mot_checkpoint(
    model: SemanticFastWAM,
    path: str | os.PathLike[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: Optional[int] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "model_config": asdict(model.config),
        "parameter_report": model.parameter_report(),
        "step": step,
    }
    if config_overrides is not None:
        payload["config_overrides"] = config_overrides
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, path)


def load_semantic_mot_checkpoint(
    model: SemanticFastWAM,
    path: str | os.PathLike[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    strict: bool = False,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    # Training checkpoints include trusted local config/metadata objects (e.g.
    # EasyDict).  PyTorch 2.6 changed the default to weights_only=True, which
    # rejects those checkpoints before their state_dict can be read.
    payload = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = payload.get("state_dict", payload)
    model.load_state_dict(state_dict, strict=strict)
    if optimizer is not None and isinstance(payload, dict) and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload if isinstance(payload, dict) else {"state_dict": state_dict}


def maybe_dump_model_summary(
    model: SemanticFastWAM,
    out_path: Optional[str | os.PathLike[str]] = None,
) -> Dict[str, Any]:
    summary = {
        "config": asdict(model.config),
        "parameter_report": model.parameter_report(),
        "size_presets": describe_model_sizes(),
    }
    if out_path is not None:
        out_path = str(out_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


__all__ = [
    "SemanticMoTConfig",
    "SemanticFastWAM",
    "PRESET_REGISTRY",
    "build_semantic_mot_config",
    "build_semantic_mot_model",
    "describe_model_sizes",
    "pretrain_video_backbone_from_wan",
    "save_semantic_mot_checkpoint",
    "load_semantic_mot_checkpoint",
    "maybe_dump_model_summary",
]
