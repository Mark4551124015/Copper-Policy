from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn

from .semantic_mot_blocks import (
    CrossAttention,
    FeedForward,
    RMSNorm,
    scaled_dot_product_attention,
    sinusoidal_embedding_1d,
)


QUERY_TYPE_H = 0
QUERY_TYPE_V = 1


class TaskAwareSlotReadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim

        self.q = nn.Linear(self.dim, self.inner_dim)
        self.k = nn.Linear(self.dim, self.inner_dim)
        self.v = nn.Linear(self.dim, self.inner_dim)
        self.o = nn.Linear(self.inner_dim, self.dim)
        self.norm_q = RMSNorm(self.inner_dim, eps=eps)
        self.norm_k = RMSNorm(self.inner_dim, eps=eps)

    def forward(
        self,
        query_tokens: torch.Tensor,
        *,
        key_tokens: torch.Tensor,
        value_tokens: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ):
        q = self.norm_q(self.q(query_tokens))
        k = self.norm_k(self.k(key_tokens))
        v = self.v(value_tokens)

        batch_size, q_len, _ = q.shape
        kv_len = k.shape[1]
        q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        logits = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if attn_bias is not None:
            logits = logits + attn_bias
        attn = logits.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(batch_size, q_len, self.inner_dim)
        out = self.o(out)
        return out


class TaskAwareResamplerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        *,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, eps=eps)
        self.read_attn = TaskAwareSlotReadAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, eps=eps)
        self.norm_ffn = nn.LayerNorm(dim, eps=eps)
        self.ffn = FeedForward(dim, int(dim * mlp_ratio), dropout=dropout)

    def forward(
        self,
        query_tokens: torch.Tensor,
        *,
        key_tokens: torch.Tensor,
        value_tokens: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ):
        delta = self.read_attn(
            self.norm_q(query_tokens),
            key_tokens=key_tokens,
            value_tokens=value_tokens,
            attn_bias=attn_bias,
        )
        query_tokens = query_tokens + delta
        return query_tokens + self.ffn(self.norm_ffn(query_tokens))


class CompactControlLatent(nn.Module):
    """Task-conditioned horizontal and vertical bands for each camera."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_tokens: int,
        depth: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        eps: float = 1e-6,
        norm_output: bool = True,
        conditioning_dim: int = 4096,
        num_views: int = 1,
        grid_h: int = 16,
        grid_w: int = 16,
        per_view_grid_sizes: Optional[tuple[tuple[int, int], ...]] = None,
        spatial_band_rows: int = 2,
        spatial_band_cols: int = 2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_tokens = int(num_tokens)
        self.num_views = int(num_views)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        if per_view_grid_sizes is None:
            self.per_view_grid_sizes = tuple((self.grid_h, self.grid_w) for _ in range(self.num_views))
        else:
            self.per_view_grid_sizes = tuple((int(h), int(w)) for h, w in per_view_grid_sizes)
        if len(self.per_view_grid_sizes) != self.num_views:
            raise ValueError(
                "per_view_grid_sizes must provide one (grid_h, grid_w) pair per view, "
                f"got {len(self.per_view_grid_sizes)} for num_views={self.num_views}"
            )
        self.per_view_tokens = tuple(int(h) * int(w) for h, w in self.per_view_grid_sizes)
        self.per_view_offsets = []
        cursor = 0
        for tokens_per_view in self.per_view_tokens:
            self.per_view_offsets.append(cursor)
            cursor += int(tokens_per_view)
        self.per_view_offsets = tuple(self.per_view_offsets)
        self.total_spatial_tokens = int(cursor)
        self.tokens_per_view = self.per_view_tokens[0]
        self.spatial_band_rows = int(spatial_band_rows)
        self.spatial_band_cols = int(spatial_band_cols)
        self.per_view_spatial_h_tokens = tuple(
            (grid_h_i + self.spatial_band_rows - 1) // self.spatial_band_rows
            for grid_h_i, _grid_w_i in self.per_view_grid_sizes
        )
        self.per_view_spatial_v_tokens = tuple(
            (grid_w_i + self.spatial_band_cols - 1) // self.spatial_band_cols
            for _grid_h_i, grid_w_i in self.per_view_grid_sizes
        )

        # Keep the original seed-to-weight mapping after dropping the frozen
        # legacy resampler. Only its Linear layers advanced the RNG.
        inner_dim = num_heads * head_dim
        hidden_dim = int(output_dim * mlp_ratio)
        for _ in range(depth):
            for fan_in, fan_out in (
                (output_dim, inner_dim),
                (input_dim, inner_dim),
                (input_dim, inner_dim),
                (inner_dim, output_dim),
                (output_dim, hidden_dim),
                (hidden_dim, output_dim),
            ):
                torch.empty(fan_out, fan_in).uniform_(-1.0, 1.0)
                torch.empty(fan_out).uniform_(-1.0, 1.0)

        self.norm_output = nn.LayerNorm(output_dim, eps=eps) if norm_output else nn.Identity()
        self._init_spatial_global_layout()
        self.conditioning_dim = int(conditioning_dim)
        comparator_hidden = max(self.output_dim * 4, 1536)
        self.conditioning_patch_proj = nn.Linear(self.input_dim, self.output_dim)
        self.conditioning_motivation_proj = nn.Linear(self.conditioning_dim, self.output_dim)
        self.conditioning_patch_to_motivation = CrossAttention(
            hidden_dim=self.output_dim,
            context_dim=self.output_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
        )
        self.conditioning_key_mlp = nn.Sequential(
            nn.Linear(self.output_dim * 3, comparator_hidden),
            nn.GELU(),
            nn.Linear(comparator_hidden, self.output_dim),
        )
        self.conditioning_value_proj = nn.Linear(self.output_dim, self.output_dim)
        self.conditioning_read_blocks = nn.ModuleList(
            TaskAwareResamplerBlock(
                dim=self.output_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                mlp_ratio=mlp_ratio,
                eps=eps,
                dropout=dropout,
            )
            for _ in range(depth)
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Older main-model checkpoints contain unused frozen resampler weights.
        obsolete = prefix + "resampler.layers."
        for key in tuple(state_dict):
            if key.startswith(obsolete):
                state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _init_spatial_global_layout(self) -> None:
        if any(grid_h_i <= 0 or grid_w_i <= 0 for grid_h_i, grid_w_i in self.per_view_grid_sizes):
            raise ValueError("grid_h/grid_w must be positive for spatial_global layout")
        if self.spatial_band_rows <= 0 or self.spatial_band_cols <= 0:
            raise ValueError("spatial_band_rows/spatial_band_cols must be positive for spatial_global layout")
        expected_tokens = sum(self.per_view_spatial_h_tokens) + sum(self.per_view_spatial_v_tokens)
        if expected_tokens != self.num_tokens:
            raise ValueError(
                f"spatial_global layout expects num_tokens={expected_tokens}, got {self.num_tokens}"
            )

        def _horizontal_band_indices(view_idx: int, slot_idx: int) -> torch.Tensor:
            grid_h_i, grid_w_i = self.per_view_grid_sizes[view_idx]
            row_start = slot_idx * self.spatial_band_rows
            row_end = min(row_start + self.spatial_band_rows, grid_h_i)
            rows = []
            base = self.per_view_offsets[view_idx]
            for row_idx in range(row_start, row_end):
                start = base + row_idx * grid_w_i
                rows.append(torch.arange(start, start + grid_w_i, dtype=torch.long))
            return torch.cat(rows, dim=0)

        def _vertical_band_indices(view_idx: int, slot_idx: int) -> torch.Tensor:
            grid_h_i, grid_w_i = self.per_view_grid_sizes[view_idx]
            col_start = slot_idx * self.spatial_band_cols
            col_end = min(col_start + self.spatial_band_cols, grid_w_i)
            cols = []
            base = self.per_view_offsets[view_idx]
            for row_idx in range(grid_h_i):
                row_base = base + row_idx * grid_w_i
                cols.append(torch.arange(row_base + col_start, row_base + col_end, dtype=torch.long))
            return torch.cat(cols, dim=0)

        def _build_mask_row(visible_indices: torch.Tensor) -> torch.Tensor:
            row = torch.full(
                (self.total_spatial_tokens,),
                float("-inf"),
                dtype=torch.float32,
            )
            row[visible_indices] = 0.0
            return row

        query_type_ids = []
        query_slot_ids = []
        query_view_ids = []
        mask_rows = []

        for view_idx in range(self.num_views):
            for slot_idx in range(self.per_view_spatial_h_tokens[view_idx]):
                query_type_ids.append(QUERY_TYPE_H)
                query_slot_ids.append(slot_idx)
                query_view_ids.append(view_idx)
                mask_rows.append(_build_mask_row(_horizontal_band_indices(view_idx, slot_idx)))
            for slot_idx in range(self.per_view_spatial_v_tokens[view_idx]):
                query_type_ids.append(QUERY_TYPE_V)
                query_slot_ids.append(slot_idx)
                query_view_ids.append(view_idx)
                mask_rows.append(_build_mask_row(_vertical_band_indices(view_idx, slot_idx)))

        self.query_content = nn.Parameter(torch.zeros(1, self.num_tokens, self.output_dim))
        nn.init.normal_(self.query_content, std=0.02)
        self.query_type_embed = nn.Embedding(3, self.output_dim)
        self.query_view_embed = nn.Embedding(self.num_views, self.output_dim)
        nn.init.normal_(self.query_type_embed.weight, std=0.02)
        nn.init.normal_(self.query_view_embed.weight, std=0.02)

        self.register_buffer("layout_query_type_ids", torch.tensor(query_type_ids, dtype=torch.long), persistent=False)
        self.register_buffer("layout_query_slot_ids", torch.tensor(query_slot_ids, dtype=torch.long), persistent=False)
        self.register_buffer("layout_query_view_ids", torch.tensor(query_view_ids, dtype=torch.long), persistent=False)
        self.register_buffer(
            "layout_query_attn_mask",
            torch.stack(mask_rows, dim=0).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _build_masked_spatial_queries(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.query_content is None or self.query_type_embed is None:
            raise RuntimeError("masked spatial query layout is not initialized")
        type_ids = self.layout_query_type_ids.to(device=device)
        slot_ids = self.layout_query_slot_ids.to(device=device)
        query = self.query_content.to(device=device, dtype=dtype)
        query = query + self.query_type_embed(type_ids).unsqueeze(0).to(dtype=dtype)

        # Do not use boolean-indexed in-place writes here.  Inductor lowers
        # them to index_put_, which CUDA Graph capture does not permit.  The
        # masks below produce exactly the same per-query H/V positions while
        # remaining a pure, capture-safe tensor expression.
        h_mask = (type_ids == QUERY_TYPE_H).to(dtype=dtype).view(1, -1, 1)
        h_pos = (slot_ids * self.spatial_band_rows).to(dtype=torch.float32)
        h_embed = sinusoidal_embedding_1d(self.output_dim, h_pos, out_dtype=dtype).unsqueeze(0)
        v_mask = (type_ids == QUERY_TYPE_V).to(dtype=dtype).view(1, -1, 1)
        v_pos = (slot_ids * self.spatial_band_cols).to(dtype=torch.float32)
        v_embed = sinusoidal_embedding_1d(self.output_dim, v_pos, out_dtype=dtype).unsqueeze(0)
        query = query + h_embed * h_mask + v_embed * v_mask

        if self.query_view_embed is not None:
            view_ids = self.layout_query_view_ids.to(device=device)
            valid_view = (view_ids >= 0).to(dtype=dtype).view(1, -1, 1)
            safe_view_ids = view_ids.clamp_min(0)
            view_embed = self.query_view_embed(safe_view_ids).unsqueeze(0).to(dtype=dtype)
            query = query + view_embed * valid_view

        return query.expand(batch_size, -1, -1)

    def _build_conditioning_mask(
        self,
        conditioning_mask: torch.Tensor,
        *,
        num_queries: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        mask = conditioning_mask.to(device=device, dtype=torch.bool)
        if mask.ndim != 2:
            raise ValueError(f"conditioning_mask must be [B,L], got {tuple(mask.shape)}")
        has_valid = mask.any(dim=-1)
        safe_mask = mask.clone()
        if (~has_valid).any():
            safe_mask[~has_valid, 0] = True
        attn_mask = torch.zeros(
            safe_mask.shape[0],
            1,
            num_queries,
            safe_mask.shape[1],
            device=device,
            dtype=dtype,
        )
        attn_mask.masked_fill_(~safe_mask[:, None, None, :], float("-inf"))
        return attn_mask, has_valid.to(device=device)

    def _forward_conditioned_queries(
        self,
        query_tokens: torch.Tensor,
        tokens: torch.Tensor,
        *,
        conditioning_context: Optional[torch.Tensor],
        conditioning_mask: Optional[torch.Tensor],
        query_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if conditioning_context is None:
            raise ValueError("The COPPER compactor requires text conditioning")
        if conditioning_context.ndim != 3:
            raise ValueError(
                "conditioning_context must be [B,L,D], "
                f"got {tuple(conditioning_context.shape)}"
            )
        if conditioning_context.shape[0] != tokens.shape[0]:
            raise ValueError(
                "conditioning_context batch mismatch: "
                f"context={conditioning_context.shape[0]} tokens={tokens.shape[0]}"
            )
        if conditioning_context.shape[-1] != self.conditioning_dim:
            raise ValueError(
                f"conditioning_context dim mismatch: expected {self.conditioning_dim}, "
                f"got {conditioning_context.shape[-1]}"
            )

        x = self.conditioning_patch_proj(tokens)
        motivation = self.conditioning_motivation_proj(conditioning_context.to(device=x.device, dtype=x.dtype))
        patch_attn_mask = None
        valid_samples = None
        if conditioning_mask is not None:
            patch_attn_mask, valid_samples = self._build_conditioning_mask(
                conditioning_mask,
                num_queries=x.shape[1],
                device=x.device,
                dtype=x.dtype,
            )
        patch_context = self.conditioning_patch_to_motivation(
            x,
            motivation,
            context_mask=patch_attn_mask,
        )
        if valid_samples is not None and (~valid_samples).any():
            patch_context = patch_context.clone()
            patch_context[~valid_samples] = 0

        fused = torch.cat([x, patch_context, x * patch_context], dim=-1)
        key_tokens = self.conditioning_key_mlp(fused)
        value_tokens = self.conditioning_value_proj(x)

        for block in self.conditioning_read_blocks:
            query_tokens = block(
                query_tokens,
                key_tokens=key_tokens,
                value_tokens=value_tokens,
                attn_bias=query_attn_bias,
            )
        return self.norm_output(query_tokens)

    def _forward_spatial_global_conditioned(
        self,
        tokens: torch.Tensor,
        *,
        conditioning_context: Optional[torch.Tensor],
        conditioning_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        expected_tokens = self.total_spatial_tokens
        if tokens.shape[1] != expected_tokens:
            raise ValueError(
                f"spatial_global expects {expected_tokens} merged spatial tokens, got {tokens.shape[1]}"
            )
        query_tokens = self._build_masked_spatial_queries(tokens.shape[0], tokens.device, tokens.dtype)
        query_attn_bias = self.layout_query_attn_mask.to(device=tokens.device, dtype=tokens.dtype).expand(
            tokens.shape[0], -1, -1, -1
        )
        return self._forward_conditioned_queries(
            query_tokens,
            tokens,
            conditioning_context=conditioning_context,
            conditioning_mask=conditioning_mask,
            query_attn_bias=query_attn_bias,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        conditioning_context: Optional[torch.Tensor] = None,
        conditioning_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.ndim == 3:
            return self._forward_spatial_global_conditioned(
                tokens,
                conditioning_context=conditioning_context,
                conditioning_mask=conditioning_mask,
            )

        if tokens.ndim == 4:
            batch_size, steps, num_tokens, dim = tokens.shape
            flat = tokens.reshape(batch_size * steps, num_tokens, dim)
            flat_conditioning_context = None
            flat_conditioning_mask = None
            if conditioning_context is not None:
                if conditioning_context.ndim != 3 or conditioning_context.shape[0] != batch_size:
                    raise ValueError(
                        "conditioning_context must be [B,L,D] when tokens are [B,T,N,D], "
                        f"got {tuple(conditioning_context.shape)} for batch_size={batch_size}"
                    )
                flat_conditioning_context = conditioning_context.unsqueeze(1).expand(-1, steps, -1, -1)
                flat_conditioning_context = flat_conditioning_context.reshape(
                    batch_size * steps,
                    conditioning_context.shape[1],
                    conditioning_context.shape[2],
                )
            if conditioning_mask is not None:
                if conditioning_mask.ndim != 2 or conditioning_mask.shape[0] != batch_size:
                    raise ValueError(
                        "conditioning_mask must be [B,L] when tokens are [B,T,N,D], "
                        f"got {tuple(conditioning_mask.shape)} for batch_size={batch_size}"
                    )
                flat_conditioning_mask = conditioning_mask.unsqueeze(1).expand(-1, steps, -1)
                flat_conditioning_mask = flat_conditioning_mask.reshape(batch_size * steps, conditioning_mask.shape[1])
            q = self._forward_spatial_global_conditioned(
                flat,
                conditioning_context=flat_conditioning_context,
                conditioning_mask=flat_conditioning_mask,
            )
            return q.view(batch_size, steps, self.num_tokens, self.output_dim)

        raise ValueError(f"Expected tokens with ndim=3 or 4, got shape {tuple(tokens.shape)}")


@torch.no_grad()
def update_ema_module(ema: nn.Module, online: nn.Module, decay: float):
    for p_ema, p in zip(ema.parameters(), online.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema.buffers(), online.buffers()):
        b_ema.copy_(b)


def build_ema_compactor(compactor: CompactControlLatent) -> CompactControlLatent:
    ema = copy.deepcopy(compactor)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema
