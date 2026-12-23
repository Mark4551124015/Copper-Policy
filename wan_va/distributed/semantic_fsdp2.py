# Copyright 2024-2026 The Robbyant Team Authors. All rights reserved.
from __future__ import annotations

import torch
try:
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
except Exception:
    fully_shard = None
    MixedPrecisionPolicy = None
try:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper as ptd_checkpoint_wrapper,
    )
except Exception:
    ptd_checkpoint_wrapper = None


def _unwrap_checkpoint_module(module):
    inner = getattr(module, "_checkpoint_wrapped_module", None)
    return inner if inner is not None else module


def _safe_get_submodule(module, name: str):
    if hasattr(module, name):
        return getattr(module, name)
    inner = _unwrap_checkpoint_module(module)
    if hasattr(inner, name):
        return getattr(inner, name)
    return None


def apply_semantic_ac(model):
    if ptd_checkpoint_wrapper is None:
        raise RuntimeError("FSDP2 activation checkpoint wrapper is unavailable in this torch build")
    mot = getattr(model, "mot", None)
    if mot is None:
        return model
    experts = getattr(mot, "experts", None)
    if experts is None:
        return model
    for stream in ("video", "action"):
        if stream not in experts:
            continue
        blocks = experts[stream].blocks
        for layer_id, block in enumerate(blocks):
            blocks[layer_id] = ptd_checkpoint_wrapper(block, preserve_rng_state=False)
    return model


def shard_semantic_model(
    model,
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    reshard_after_forward: bool = True,
):
    if fully_shard is None or MixedPrecisionPolicy is None:
        raise RuntimeError("FSDP2 fully_shard / MixedPrecisionPolicy is unavailable in this torch build")
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config = {"mp_policy": mp_policy, "reshard_after_forward": bool(reshard_after_forward)}

    mot = getattr(model, "mot", None)
    if mot is None:
        raise AttributeError("Semantic model missing `mot`; cannot apply semantic fsdp2 sharding.")

    experts = getattr(mot, "experts", None)
    if experts is None or "video" not in experts or "action" not in experts:
        raise AttributeError("Semantic model `mot` missing video/action experts; cannot apply semantic fsdp2.")

    for stream in ("video", "action"):
        blocks = experts[stream].blocks
        for block in blocks:
            self_attn = _safe_get_submodule(block, "self_attn")
            cross_attn = _safe_get_submodule(block, "cross_attn")
            ffn = _safe_get_submodule(block, "ffn")
            if self_attn is None or cross_attn is None or ffn is None:
                raise AttributeError(
                    "Unsupported semantic ExpertBlock structure. "
                    f"Expected self_attn/cross_attn/ffn, got "
                    f"self_attn={self_attn is not None}, "
                    f"cross_attn={cross_attn is not None}, ffn={ffn is not None}"
                )
            # ExpertBlock.forward calls into self_attn/cross_attn/ffn internals
            # directly (for example self_attn.project_qkv() and self_attn.o(...)).
            # Under FSDP2, fully sharding those submodules separately leaves their
            # parameters as DTensors unless the submodule forward hook runs, which
            # is bypassed by those direct method/attribute calls. Shard at the
            # block boundary instead so the whole block is unsharded before any of
            # those internal calls execute.
            fully_shard(block, **fsdp_config)

    fully_shard(model, **fsdp_config)
    return model
