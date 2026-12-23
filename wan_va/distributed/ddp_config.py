# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""
DDP model configuration utilities.

This module provides:
- Uniform parameter dtype conversion for DDP (aligning with FSDP param_dtype behavior)
- Optional FP32 gradient communication hook for all-reduce (aligning with FSDP reduce_dtype=float32)
- GradScaler helpers for float16 training
"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def _wrap_ddp_with_static_graph(
    model,
    *,
    device_ids,
    output_device,
    find_unused_parameters,
    broadcast_buffers,
    gradient_as_bucket_view,
    static_graph,
):
    ddp_kwargs = dict(
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers,
        gradient_as_bucket_view=gradient_as_bucket_view,
    )
    if static_graph:
        try:
            return DDP(model, static_graph=True, **ddp_kwargs)
        except TypeError:
            wrapped = DDP(model, **ddp_kwargs)
            if hasattr(wrapped, "_set_static_graph"):
                wrapped._set_static_graph()
            return wrapped
    return DDP(model, **ddp_kwargs)


class _FP32AllReduceState:
    """State for DDP comm hook that reduces selected gradient buckets in FP32."""

    def __init__(self, process_group, fp32_param_ids=None):
        self.process_group = process_group
        self.world_size = dist.get_world_size(process_group)
        self.fp32_param_ids = set(fp32_param_ids or ())


def _bucket_should_reduce_fp32(state: _FP32AllReduceState, bucket) -> bool:
    if not state.fp32_param_ids:
        return True
    params_fn = getattr(bucket, "parameters", None)
    if params_fn is None:
        return False
    bucket_params = params_fn()
    return any(id(param) in state.fp32_param_ids for param in bucket_params)


def _fp32_allreduce_hook(state: _FP32AllReduceState, bucket):
    """
    All-reduce DDP gradient bucket in FP32, then cast back to the original bucket dtype.

    This mirrors the communication aspect of FSDP reduce_dtype=float32 while still
    keeping model params in param_dtype (e.g., bf16/fp16).
    """
    bucket_buffer = bucket.buffer()

    if not _bucket_should_reduce_fp32(state, bucket):
        fut = dist.all_reduce(bucket_buffer, group=state.process_group, async_op=True).get_future()

        def _post_allreduce_native(fut):
            reduced = fut.value()[0]
            reduced.div_(state.world_size)
            return reduced

        return fut.then(_post_allreduce_native)

    fp32_bucket = bucket_buffer.to(torch.float32)

    fut = dist.all_reduce(fp32_bucket, group=state.process_group, async_op=True).get_future()

    def _post_allreduce(fut):
        reduced_fp32 = fut.value()[0]
        reduced_fp32.div_(state.world_size)
        return reduced_fp32.to(bucket_buffer.dtype)

    return fut.then(_post_allreduce)


def _collect_selected_param_ids(model, name_tokens):
    if not name_tokens:
        return set()

    tokens = tuple(name_tokens)
    selected = set()
    for name, param in model.named_parameters(recurse=True):
        if any(token in name for token in tokens):
            selected.add(id(param))
    return selected


def _keep_selected_tensors_fp32(model, keep_in_fp32_modules):
    """
    Keep selected parameters/buffers in FP32 based on name tokens.

    Diffusers-style `_keep_in_fp32_modules` is typically a list of name fragments
    (e.g. "time_embedder", "norm1", "scale_shift_table").
    """
    if not keep_in_fp32_modules:
        return

    keep_tokens = tuple(keep_in_fp32_modules)

    for name, param in model.named_parameters(recurse=True):
        if torch.is_floating_point(param) and any(token in name for token in keep_tokens):
            param.data = param.data.to(torch.float32)

    for name, buf in model.named_buffers(recurse=True):
        if torch.is_floating_point(buf) and any(token in name for token in keep_tokens):
            buf.data = buf.data.to(torch.float32)


def configure_model_ddp(
    model,
    param_dtype,
    device,
    device_ids,
    local_rank,
    ddp_find_unused_parameters=False,
    ddp_static_graph=False,
    broadcast_buffers=False,
    use_fp32_grad_allreduce=True,
    keep_in_fp32_modules=None,
    fp32_grad_allreduce_modules=None,
):
    """
    Configure model for DDP training, matching FSDP behavior.

    All parameters (including action) are converted to param_dtype,
    matching FSDP's MixedPrecisionPolicy(param_dtype=...) behavior.

    Parameters:
    - model: The model to configure (loaded in FP32)
    - param_dtype: Target dtype for ALL parameters (e.g., torch.bfloat16, torch.float16)
    - device: Target device (e.g., torch.device('cuda:0'))
    - device_ids: List of device IDs for DDP
    - local_rank: Local rank of current process
    - ddp_find_unused_parameters: Whether to find unused parameters
    - ddp_static_graph: Whether to enable DDP static graph mode
    - broadcast_buffers: Whether to broadcast buffers
    - use_fp32_grad_allreduce: Whether to all-reduce gradient buckets in FP32
    - keep_in_fp32_modules: Optional list of name tokens to force FP32
    - fp32_grad_allreduce_modules: Optional list of name tokens whose gradient buckets
      should be all-reduced in FP32; if omitted, all buckets use FP32 reduce

    Returns:
    - Wrapped model for DDP training

    Key Behavior (matches FSDP):
    - model.to(param_dtype): Convert ALL parameters to target dtype
    - restore selected FP32 tensors via keep_in_fp32_modules
    - model.to(device): Move to GPU
    - Wrap with DDP
    - Optionally register FP32 gradient communication hook
    - No selective precision (all params same dtype, aligns with FSDP)
    """
    # Convert all parameters to param_dtype (matching FSDP's MixedPrecisionPolicy)
    model.to(param_dtype)

    # Keep selected modules/tensors in FP32 (Diffusers-style _keep_in_fp32_modules)
    if keep_in_fp32_modules is None:
        keep_in_fp32_modules = getattr(model, '_keep_in_fp32_modules', None)
    _keep_selected_tensors_fp32(model, keep_in_fp32_modules)

    # Move model to device
    model.to(device)

    # Wrap with DDP
    fp32_reduce_param_ids = None
    if fp32_grad_allreduce_modules is None:
        fp32_grad_allreduce_modules = getattr(model, '_fp32_grad_allreduce_modules', None)
    if fp32_grad_allreduce_modules:
        fp32_reduce_param_ids = _collect_selected_param_ids(model, fp32_grad_allreduce_modules)

    if dist.is_initialized():
        model = _wrap_ddp_with_static_graph(
            model,
            device_ids=device_ids,
            output_device=local_rank,
            find_unused_parameters=ddp_find_unused_parameters,
            static_graph=ddp_static_graph,
            broadcast_buffers=broadcast_buffers,
            gradient_as_bucket_view=True,
        )

        # Register FP32 communication hook to align DDP gradient all-reduce precision
        # with FSDP's reduce_dtype=float32 behavior.
        if use_fp32_grad_allreduce and dist.get_world_size() > 1:
            model.register_comm_hook(
                state=_FP32AllReduceState(model.process_group, fp32_param_ids=fp32_reduce_param_ids),
                hook=_fp32_allreduce_hook,
            )

    return model


def should_use_grad_scaler(dtype: torch.dtype) -> bool:
    """
    Determine if GradScaler should be used for mixed precision training.

    Parameters:
    - dtype: The compute dtype (e.g., torch.float16, torch.bfloat16)

    Returns:
    - True if dtype is float16 (underflow risk, requires scaling)
    - False if dtype is bfloat16 (no underflow risk)

    Notes:
    - float16 has smaller representable range, risks gradient underflow
    - bfloat16 has full FP32 exponent range, no underflow risk
    """
    return dtype == torch.float16


class DDPMixedPrecisionContext:
    """
    Autocast context manager for DDP training with optional GradScaler.

    Behavior:
    - Parameters remain in FP32 (original loaded dtype)
    - Autocast during forward pass converts specified ops to compute_dtype
    - Only float16 requires GradScaler to prevent underflow
    - bfloat16 does not need GradScaler (full FP32 exponent range)

    Usage:
        mp_context = DDPMixedPrecisionContext(dtype=torch.bfloat16)

        for batch in dataloader:
            with mp_context.autocast_context():
                output = model(input_dict)
                loss = compute_loss(output)

            if mp_context.use_scaler:
                loss = mp_context.scaler.scale(loss)

            loss.backward()

            if mp_context.use_scaler:
                mp_context.scaler.unscale_(optimizer)
                mp_context.scaler.step(optimizer)
                mp_context.scaler.update()
            else:
                optimizer.step()
    """

    def __init__(self, dtype: torch.dtype):
        """
        Initialize context for mixed precision autocast.

        Parameters:
        - dtype: Compute dtype for autocast (e.g., torch.bfloat16, torch.float16)
        """
        self.dtype = dtype
        self.use_scaler = should_use_grad_scaler(dtype)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_scaler else None

    def autocast_context(self):
        """Return autocast context manager for forward pass."""
        return torch.autocast(device_type='cuda', dtype=self.dtype)

    def maybe_scale_loss(self, loss):
        """Scale loss before backward if using GradScaler (float16 only)."""
        if self.use_scaler:
            return self.scaler.scale(loss)
        return loss

    def maybe_unscale_grads(self, optimizer):
        """Unscale gradients if using GradScaler (float16 only)."""
        if self.use_scaler:
            self.scaler.unscale_(optimizer)

    def maybe_step_scaler(self):
        """Step scaler if using GradScaler (float16 only)."""
        if self.use_scaler:
            self.scaler.step(self.optimizer if hasattr(self, 'optimizer') else None)
            self.scaler.update()

    def set_optimizer(self, optimizer):
        """Attach optimizer for step() calls (needed for GradScaler)."""
        self.optimizer = optimizer
