"""Shared COPPER recipe and the benchmark-specific settings."""

import base64
import json
import os
import struct
from copy import deepcopy
from pathlib import Path

import torch
from easydict import EasyDict


def _decode_mean_b64(value: str) -> list[float]:
    raw = base64.b64decode(value)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _load_vjepa_spatial_norm(dataset_root: str | Path, vjepa_subdir: str) -> tuple[list[float] | None, float, str]:
    root = Path(dataset_root)
    candidates = [
        root / "vjepa_spatial_norm.json",
        root / vjepa_subdir / "vjepa_spatial_norm.json",
    ]
    norm_path = candidates[0]
    for candidate in candidates:
        if candidate.exists():
            norm_path = candidate
            break
    if not norm_path.exists():
        return None, 1.0, str(norm_path)
    payload = json.loads(norm_path.read_text(encoding="utf-8"))
    return _decode_mean_b64(payload["mean_b64"]), float(payload["global_scale"]), str(norm_path)


_COMMON = EasyDict()
# Distributed execution
_COMMON.distributed_backend = 'ddp'
_COMMON.ddp_find_unused_parameters = False
_COMMON.ddp_static_graph = True
_COMMON.fsdp_wrap_policy = 'expert_block'
_COMMON.fsdp_min_num_params = 5_000_000
_COMMON.fsdp_sharding_strategy = 'full_shard'
_COMMON.fsdp_use_orig_params = True
_COMMON.fsdp_sync_module_states = False
_COMMON.fsdp_limit_all_gathers = True
_COMMON.fsdp_cpu_offload = False
_COMMON.fsdp2_reduce_dtype = 'fp32'
_COMMON.fsdp2_reshard_after_forward = True
_COMMON.fsdp2_apply_ac = False

# Precision and training reproducibility
_COMMON.param_dtype = torch.bfloat16
_COMMON.enable_fp32_modules = False
_COMMON.enable_custom_fp32_precision = False
_COMMON.seed = 42

# Checkpoint schedule
_COMMON.dense_save_interval = 1000
_COMMON.gc_interval = 1000

# Optimizer and learning-rate schedule
_COMMON.optimizer_sharding = 'none'
_COMMON.learning_rate = 1e-4
_COMMON.video_lr_multiplier = 2.0
_COMMON.lr_scheduler_eta_min = 1e-5
_COMMON.beta1 = 0.9
_COMMON.beta2 = 0.95
_COMMON.weight_decay = 0.01
_COMMON.warmup_steps = 1000
_COMMON.lr_scheduler_type = 'cosine'
_COMMON.ipe = 1.0
_COMMON.ipe_scale = 1.25
_COMMON.ema_anneal_type = None
_COMMON.end_ema = None
_COMMON.max_grad_norm = 2.0

# Sampling and dataloader
_COMMON.batch_size = 16
_COMMON.gradient_accumulation_steps = 1
_COMMON.load_worker = 2
_COMMON.num_steps = None
_COMMON.sample_index_mode = 'frame'
_COMMON.dataset_variant = 'mix'
_COMMON.dataset_repo_allowlist = None
_COMMON.task_allowlist = None
_COMMON.val_set_proportion = 0.0
_COMMON.val_set_seed = 42
_COMMON.val_eval_interval = 0
_COMMON.val_eval_proportion = 1.0
_COMMON.val_num_batches = None
_COMMON.val_batch_size = None
_COMMON.best_val_checkpoint_enabled = False
_COMMON.dataloader_prefetch_factor = 2
_COMMON.dataloader_pin_memory = True
_COMMON.dataloader_timeout = 0

# Teacher and conditioning
_COMMON.teacher_latent_norm_enabled = True
_COMMON.compact_conditioning_dim = None
_COMMON.force_last_frame_supervise = False
_COMMON.robotwin_qpos_action_mode = 'abs_qpos'

# Actions and normalization
_COMMON.action_norm_mode = 'z-score'
_COMMON.action_zscore_exclude_dims = []
_COMMON.chunk_stride = 1
_COMMON.teacher_compression_skip = 1
_COMMON.require_last_teacher_tail = True
_COMMON.min_teacher_steps = 1

# Data formats and text conditioning
_COMMON.latent_subdir = 'WAN2.2_latents/latents'
_COMMON.text_emb_subdir = 'text_emb/T5'
_COMMON.instruction_template = "A video recorded from a robot's point of view executing the following instruction: {task}"
_COMMON.dino_subdir = 'latents/DINO'
_COMMON.vjepa_subdir = 'latents/VJEPA'
_COMMON.lmdb_subdir = 'lmdb'
_COMMON.pixel_source = 'dino_frames'
_COMMON.mp4_decoder = 'libdav1d'
_COMMON.pixel_normalize_to_neg1_pos1 = True
_COMMON.return_latents = False
_COMMON.return_text_emb = True
_COMMON.allow_missing_latents = False
_COMMON.num_init_worker = 8
_COMMON.cfg_prob = 0.0
_COMMON.text_emb_use_padding_mask = True

# Backbone and teacher
_COMMON.teacher_dim = 1024
_COMMON.text_dim = 4096
_COMMON.image_patch_size = 16
_COMMON.model_size = 'good_params'
_COMMON.lambda_action = 1.0
_COMMON.teacher_mode = 'vjepa'
_COMMON.teacher_type = 'vjepa'
_COMMON.compact_encoder_type = 'vjepa'
_COMMON.keep_registers = False
_COMMON.compute_register_loss = False

# Proprioception and camera layout
_COMMON.use_proprio = True
_COMMON.proprio_injection_mode = 'context'
_COMMON.proprio_dropout_prob = 0.0
_COMMON.proprio_zscore_exclude_dims = []
_COMMON.proprio_norm_clip = 5.0
_COMMON.proprio_norm_stat = None
_COMMON.use_view_embed = False
_COMMON.action_hidden_dim = None

# Flow and WAN initialization
_COMMON.dropout = 0.0
_COMMON.eps = 1e-06
_COMMON.flow_eps = 1e-05
_COMMON.flow_logit_normal_std = 1.0
_COMMON.flow_shift = 5.0
_COMMON.flow_num_train_timesteps = 1000
_COMMON.use_gradient_checkpointing = True
_COMMON.pretrain_video_backbone = 'pretrained_weights/WAN22/transformer'
_COMMON.pretrain_video_backbone_init_action = True
_COMMON.pretrain_video_backbone_interpolate_action = True
_COMMON.pretrain_video_backbone_init_cross_attn = False
_COMMON.pretrain_video_backbone_init_ffn = False
_COMMON.hidden_dim = None
_COMMON.num_layers = None
_COMMON.num_heads = None
_COMMON.head_dim = None
_COMMON.mlp_ratio = None
_COMMON.num_register_tokens = None

# Compactor
_COMMON.compact_latent_enabled = True
_COMMON.compact_encoder_dim = 1024
_COMMON.compact_use_cached = True
_COMMON.compact_dim = 384
_COMMON.compact_depth = 4
_COMMON.compact_num_heads = 6
_COMMON.compact_head_dim = 64
_COMMON.compact_mlp_ratio = 4.0
_COMMON.compact_dropout = 0.0
_COMMON.compact_norm_output = True
_COMMON.compact_spatial_band_rows = 2
_COMMON.compact_spatial_band_cols = 2

# EMA and future supervision
_COMMON.compact_use_ema = True
_COMMON.compact_ema_decay = 0.996
_COMMON.compact_ema_update_every = 1
_COMMON.enable_future_loss = True
_COMMON.enable_compact_future = True
_COMMON.lambda_compact_future = 1.0
_COMMON.debug_abs_token_stats = False
_COMMON.compact_detach_future_target = True
_COMMON.compact_detach_now_encoder = True
_COMMON.compact_action_uses_all_tokens = True
_COMMON.compact_future_uses_core_tokens = True

# Current-frame spatial encoder
_COMMON.default_joint_future_denoising = None
_COMMON.grid_sampler_num_tokens_per_view = None
_COMMON.grid_sampler_coord_embed = True
_COMMON.current_spatial_dino_model_name_or_path = 'pretrained_weights/dinov2-with-registers-large'
_COMMON.gradient_checkpointing_interval = 4
_COMMON.train_compile_dino = True
_COMMON.train_compile_mot = True
_COMMON.train_compile_mode = 'default'
_COMMON.pixel_transfer_uint8 = True
_COMMON.metrics_jsonl = True
_COMMON.dense_save_windows = ((1000, 1000, 1000), (10000, 20000, 10000))


_LIBERO = EasyDict()
_LIBERO.__name__ = 'COPPER LIBERO'
_LIBERO.save_root = 'train_out'
_LIBERO.save_interval = 30000
_LIBERO.dense_save_last_steps = 3000
_LIBERO.num_epochs = 15
_LIBERO.robotwin_action_space = 'eef'
_LIBERO.robotwin_action_type = 'ee'
_LIBERO.env_type = 'none'
_LIBERO.obs_cam_keys = ['observation.images.image', 'observation.images.wrist_image']
_LIBERO.action_dim = 7
_LIBERO.action_per_frame = 2
_LIBERO.norm_stat = {
    'mean': [
        0.0618831284549259, 0.08701013409377131, -0.09098753582797833,
        0.0005711871427809853, 0.005523421982727656, -0.005017155657792082,
        0.5262555238677551,
    ],
    'std': [
        0.3350334558118185, 0.37854472324553656, 0.44376765641279264,
        0.03920756640316548, 0.06304128440900078, 0.07838785125536757,
        0.49931017214295237,
    ],
}
_LIBERO.delta_action_dim_mask = [True, True, True, True, True, True, False]
_LIBERO.future_blocks = 16
_LIBERO.teacher_compression_frames = 2
_LIBERO.full_horizon_teacher_coverage = True
_LIBERO.future_pool_size = 2
_LIBERO.future_semantic_steps = None
_LIBERO.action_frame_ratio = None
_LIBERO.text_emb_max_tokens = 64
_LIBERO.per_view_image_sizes = ((224, 224), (224, 224))
_LIBERO.proprio_dim = 8
_LIBERO.proprio_norm_mode = 'min/max'
_LIBERO.view_rope_layout = 'horizontal'
_LIBERO.compact_view_rope_layout = 'horizontal'
_LIBERO.compact_future_target_pool_mode = 'mean'
_LIBERO.grid_sampler_num_tokens = 16
_LIBERO.grid_sampler_global_canvas = False
_LIBERO.eval_vjepa_anchor_temporal_mode = 'prev_or_self'
_LIBERO.eval_vjepa_anchor_prev_offset = 1
_LIBERO.grid_sampler_share_coord_head = True
_LIBERO.legacy_batched_view_dino_encoder = True


_ROBOTWIN = EasyDict()
_ROBOTWIN.__name__ = 'COPPER RoboTwin'
_ROBOTWIN.host = '0.0.0.0'
_ROBOTWIN.port = 29536
_ROBOTWIN.enable_offload = False
_ROBOTWIN.save_root = './train_out'
_ROBOTWIN.save_interval = 10**9
_ROBOTWIN.dense_save_last_steps = 5000
_ROBOTWIN.num_epochs = 10
_ROBOTWIN.robotwin_action_space = 'joint'
_ROBOTWIN.robotwin_action_type = 'qpos'
_ROBOTWIN.infer_mode = 'server'
_ROBOTWIN.num_inference_steps = 20
_ROBOTWIN.obs_cam_keys = [
    'observation.images.cam_high',
    'observation.images.cam_left_wrist',
    'observation.images.cam_right_wrist',
]
_ROBOTWIN.env_type = 'robotwin_tshape'
_ROBOTWIN.video_layout = 'per_view'
_ROBOTWIN.action_dim = 14
_ROBOTWIN.action_per_frame = 8
_ROBOTWIN.norm_stat = {}
_ROBOTWIN.delta_action_dim_mask = [False] * 14
_ROBOTWIN.future_blocks = 4
_ROBOTWIN.teacher_compression_frames = 1
_ROBOTWIN.full_horizon_teacher_coverage = False
_ROBOTWIN.future_pool_size = 1
_ROBOTWIN.future_semantic_steps = 4
_ROBOTWIN.action_frame_ratio = 4.0
_ROBOTWIN.text_emb_max_tokens = 128
_ROBOTWIN.per_view_image_sizes = ((256, 320), (128, 160), (128, 160))
_ROBOTWIN.proprio_dim = 14
_ROBOTWIN.video_context_uses_proprio = False
_ROBOTWIN.proprio_norm_mode = 'z-score'
_ROBOTWIN.view_rope_layout = 'robotwin_tshape'
_ROBOTWIN.compact_view_rope_layout = 'robotwin_tshape'
_ROBOTWIN.compact_future_target_pool_mode = 'last'
_ROBOTWIN.grid_sampler_num_tokens = 32
_ROBOTWIN.grid_sampler_global_canvas = True
_ROBOTWIN.robotwin_current_view_resize_mode = 'direct'
_ROBOTWIN.debug_probe_enabled = False
_ROBOTWIN.debug_probe_interval = 1
_ROBOTWIN.debug_probe_rank0_only = False
_ROBOTWIN.debug_probe_timeout_sec = 0
_ROBOTWIN.debug_grad_after_backward = False
_ROBOTWIN.debug_layers = [1505]


def _build_config(overrides, *, dataset_env, default_dataset, single_frame):
    cfg = deepcopy(_COMMON)
    cfg.update(deepcopy(overrides))
    cfg.dataset_path = os.environ.get(dataset_env, default_dataset)
    cfg.empty_emb_path = os.path.join(cfg.dataset_path, "empty_emb.pt")
    cfg.num_views = len(cfg.obs_cam_keys)
    cfg.per_view_image_size = cfg.per_view_image_sizes[0]
    if single_frame:
        cfg.robotwin_source_video_keys = list(cfg.obs_cam_keys)

    return cfg


def prepare_training_norm(cfg):
    """Resolve visual statistics only for the selected training job."""
    online = os.environ.get("MODE") == "online"
    single_frame = cfg.env_type == "robotwin_tshape"
    if online:
        cfg.update(online_vjepa=True, pixel_source="mp4", mp4_decoder="pyav", load_worker=8)
        if single_frame:
            cfg.online_vjepa_single_frame = True
    if not cfg.teacher_latent_norm_enabled:
        return
    mean, scale, path = _load_vjepa_spatial_norm(cfg.dataset_path, cfg.vjepa_subdir)
    if mean is None and online:
        assets = _ASSETS / "robotwin" if single_frame else _ASSETS
        mean, scale, path = _load_vjepa_spatial_norm(assets, cfg.vjepa_subdir)
    if mean is None:
        raise FileNotFoundError(f"Missing training normalization: {path}")
    cfg.update(
        dino_spatial_mean=mean,
        dino_spatial_global_scale=scale,
        dino_spatial_norm_path=path,
    )


_ASSETS = Path(__file__).resolve().parent / "assets"


def libero_config():
    return _build_config(
        _LIBERO,
        dataset_env="DATASET_DIR",
        default_dataset="data/libero",
        single_frame=False,
    )


def robotwin_config():
    return _build_config(
        _ROBOTWIN,
        dataset_env="ROBOTWIN_DATASET_DIR",
        default_dataset="data/robotwin",
        single_frame=True,
    )
