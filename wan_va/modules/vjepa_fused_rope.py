"""Fixed-grid VJEPA rotary tables with a single full-head rotation expression.

Retains upstream frequency construction and each multiply/add's original dtype.
The final Q/K cast matches SDPA autocast, avoiding per-axis FP32 concatenation.
"""
from types import MethodType

import torch
from torch.nn import functional as F


def rotate_full_head(x, cosine, sine, context):
    pairs = x.unflatten(-1, (-1, 2))
    a, b = pairs.unbind(-1)
    rotated = torch.stack((-b, a), dim=-1).flatten(-2)
    value = x * cosine + rotated * sine
    return torch.where(context, value, x).to(x.dtype)


def attention_forward(self, x, mask=None, T=None, H_patches=None, W_patches=None, return_attn=False):
    if (mask is not None or not self.use_sdpa or T != 1
            or (H_patches, W_patches) != self._fast_rope_grid):
        return self._fast_rope_original(x, mask=mask, T=T, H_patches=H_patches,
                                        W_patches=W_patches, return_attn=return_attn)
    batch, length, channels = x.shape
    qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q = rotate_full_head(q, self._fast_rope_cos, self._fast_rope_sin, self._fast_rope_context)
    k = rotate_full_head(k, self._fast_rope_cos, self._fast_rope_sin, self._fast_rope_context)
    result = F.scaled_dot_product_attention(q, k, v, dropout_p=self.proj_drop_prob,
                                             is_causal=self.is_causal)
    result = result.transpose(1, 2).reshape(batch, length, channels)
    result = self.proj_drop(self.proj(result))
    return result, None


def install_fused_rope(model, grid):
    getters = ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")
    if not all(getattr(torch.backends.cuda, name)() for name in getters):
        raise RuntimeError("Fused VJEPA rotary path requires default SDPA backends")
    count = 0
    for module in model.modules():
        if type(module).__name__ != "RoPEAttention":
            continue
        module._fast_rope_original = module.forward
        module._fast_rope_grid = tuple(grid)
        for name in ("cos", "sin", "context"):
            module.register_buffer("_fast_rope_" + name, None, persistent=False)
        module.forward = MethodType(attention_forward, module)
        count += 1
    if not count:
        raise RuntimeError("No VJEPA RoPEAttention modules found")


def prepare_fused_rope(model, device, dtype):
    for module in model.modules():
        if not hasattr(module, "_fast_rope_grid"):
            continue
        height, width = module._fast_rope_grid
        positions = torch.arange(height * width, device=device)
        depth_pos, height_pos, width_pos = module.separate_positions(positions, height, width)
        if module.interpolate_rope:
            height_pos = height_pos * (module.pretrained_grid_size - 1) / (height - 1)
            width_pos = width_pos * (module.pretrained_grid_size - 1) / (width - 1)
        cosines, sines = [], []
        for dim, pos in zip((module.d_dim, module.h_dim, module.w_dim), (depth_pos, height_pos, width_pos)):
            omega = torch.arange(dim // 2, dtype=dtype, device=device)
            omega /= dim / 2.0
            omega = 1.0 / 10000**omega
            freq = torch.einsum("..., f -> ... f", pos, omega)
            cosines.append(freq.cos().repeat_interleave(2, dim=-1))
            sines.append(freq.sin().repeat_interleave(2, dim=-1))
        remaining = module.head_dim - sum((module.d_dim, module.h_dim, module.w_dim))
        if remaining:
            cosines.append(torch.ones(height * width, remaining, device=device, dtype=cosines[0].dtype))
            sines.append(torch.zeros(height * width, remaining, device=device, dtype=sines[0].dtype))
        cosine, sine = torch.cat(cosines, -1), torch.cat(sines, -1)
        prefix = int(module.has_cls_first)
        suffix = module.n_registers
        length = prefix + height * width + suffix
        full_cos = torch.ones(length, module.head_dim, device=device, dtype=cosine.dtype)
        full_sin = torch.zeros_like(full_cos)
        full_cos[prefix:prefix + height * width] = cosine
        full_sin[prefix:prefix + height * width] = sine
        context = torch.zeros(length, module.head_dim, device=device, dtype=torch.bool)
        # The remaining head channels are copied unchanged by upstream.
        rotated_dim = module.head_dim - remaining
        context[prefix:prefix + height * width, :rotated_dim] = True
        module._fast_rope_cos = full_cos[None, None]
        module._fast_rope_sin = full_sin[None, None]
        module._fast_rope_context = context[None, None]
