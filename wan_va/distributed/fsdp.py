# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import gc

import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)

def apply_ac(model):
    """Apply activation checkpointing to the model."""
    for layer_id, transformer_block in enumerate(model.blocks):
        transformer_block = ptd_checkpoint_wrapper(transformer_block, preserve_rng_state=False)
        model.blocks[layer_id] = transformer_block


def _unwrap_checkpoint_module(module):
    """Return the underlying module if wrapped by checkpoint_wrapper."""
    inner = getattr(module, "_checkpoint_wrapped_module", None)
    return inner if inner is not None else module


def _safe_get_submodule(block, name):
    """Find submodule on block, falling back to wrapped inner module when needed."""
    if hasattr(block, name):
        return getattr(block, name)
    inner = _unwrap_checkpoint_module(block)
    if hasattr(inner, name):
        return getattr(inner, name)
    return None


def shard_model(model,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32):
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config = {"mp_policy": mp_policy, "reshard_after_forward": True}

    for block in model.blocks:
        # Check if this is a MoT dual-stream block (self_attn indicates MoT)
        self_attn = _safe_get_submodule(block, "self_attn")

        if self_attn is not None:
            # MoT dual-stream transformer block
            # Shard video self-attention
            fully_shard(self_attn, **fsdp_config)

            # Shard cross-attention (shared text K/V between video and action queries)
            cross_attn = _safe_get_submodule(block, "cross_attn")
            if cross_attn is None:
                raise AttributeError("MoT block has self_attn but missing cross_attn")
            fully_shard(cross_attn, **fsdp_config)

            # Shard video FFN
            video_ffn = _safe_get_submodule(block, "video_ffn")
            if video_ffn is None:
                raise AttributeError("MoT block has self_attn but missing video_ffn")
            fully_shard(video_ffn, **fsdp_config)

            # Shard action FFN
            action_ffn = _safe_get_submodule(block, "action_ffn")
            if action_ffn is None:
                raise AttributeError("MoT block has self_attn but missing action_ffn")
            fully_shard(action_ffn, **fsdp_config)
        else:
            # Old WAN single-stream transformer block (attn1/attn2/ffn)
            attn1 = _safe_get_submodule(block, "attn1")
            attn2 = _safe_get_submodule(block, "attn2")
            ffn = _safe_get_submodule(block, "ffn")

            if attn1 is None or attn2 is None or ffn is None:
                raise AttributeError(
                    f"Unsupported transformer block structure. "
                    f"Expected either MoT (self_attn/cross_attn/video_ffn/action_ffn) "
                    f"or WAN (attn1/attn2/ffn). Got: self_attn={self_attn is not None}, "
                    f"attn1={attn1 is not None}, attn2={attn2 is not None}, ffn={ffn is not None}"
                )

            fully_shard(attn1, **fsdp_config)
            fully_shard(attn2, **fsdp_config)
            fully_shard(ffn, **fsdp_config)

        # Shard the entire block
        fully_shard(block, **fsdp_config)

    # Shard the model root
    fully_shard(model, **fsdp_config)
    return model


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
