# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Packed sampler and true token-packing collate utilities.

This module provides:
1. Greedy token-budget packing of sample indices.
2. Distributed sharding over packed batches (rank-wise non-overlapping packs).
3. Collate that concatenates valid sequences directly (no pad-to-max-T).
"""

import math
from typing import Iterator, List

import torch
from torch.utils.data import Sampler


class PackedBatchSampler(Sampler[List[int]]):
    """Sampler that packs samples up to max_seq_len tokens per batch.

    Greedy packing strategy:
    1. Take first sample, add to current batch
    2. If tokens < max_seq_len, continue adding samples
    3. If next sample would exceed max_seq_len, start new batch
    4. The overflowing sample becomes first of next batch

    Each epoch reshuffles and repacks.
    """

    def __init__(
        self,
        dataset,
        max_seq_len: int,
        shuffle: bool = True,
        seed: int = 0,
    ):
        self.dataset = dataset
        self.max_seq_len = max_seq_len
        self.shuffle = shuffle
        self.seed = seed
        self._current_epoch = 0
        self._token_cache = {}

    def set_epoch(self, epoch: int):
        """Called by DistributedSampler wrapper to set epoch for shuffling."""
        self._current_epoch = epoch

    def _estimate_tokens_from_sample(self, sample: dict) -> int:
        """Fallback exact-ish token count from returned sample tensors."""
        latents = sample.get("latents", None)
        actions = sample.get("actions", None)
        text_emb = sample.get("text_emb", None)

        video_tokens = 0
        action_tokens = 0
        text_tokens = 0

        if torch.is_tensor(latents):
            # latents: (C, T, H, W)
            video_tokens = 2 * int(latents.shape[1]) * int(latents.shape[2]) * int(latents.shape[3])

        if torch.is_tensor(actions):
            # actions: (C, T, N, 1)
            action_tokens = 2 * int(actions.shape[1]) * int(actions.shape[2]) * int(actions.shape[3])

        if torch.is_tensor(text_emb):
            # text_emb: (L, D), token count = L
            text_tokens = int(text_emb.shape[0])

        total = video_tokens + action_tokens + text_tokens
        return max(1, total)

    def _get_sample_tokens(self, idx: int) -> int:
        cached = self._token_cache.get(idx, None)
        if cached is not None:
            return cached

        try:
            sample = self.dataset[idx]
            tokens = self._estimate_tokens_from_sample(sample)
        except Exception:
            tokens = max(1, self.max_seq_len // 2)

        self._token_cache[idx] = tokens
        return tokens

    def _pack_samples(self, indices: List[int]) -> List[List[int]]:
        """Pack indices into batches using greedy token-based packing."""
        packs = []
        current_pack = []
        current_tokens = 0
        i = 0

        while i < len(indices):
            idx = indices[i]
            sample_tokens = self._get_sample_tokens(idx)

            if not current_pack:
                # First sample of batch
                current_pack.append(idx)
                current_tokens = sample_tokens
                i += 1
            elif current_tokens + sample_tokens <= self.max_seq_len:
                # Sample fits in current batch
                current_pack.append(idx)
                current_tokens += sample_tokens
                i += 1
            else:
                # Sample doesn't fit: end current batch
                # Don't increment i, so this sample will be first of next batch
                packs.append(current_pack)
                current_pack = []
                current_tokens = 0

        # Add last batch if non-empty
        if current_pack:
            packs.append(current_pack)

        return packs

    def _build_packs_for_epoch(self) -> List[List[int]]:
        """Build all packed batches for the current epoch."""
        generator = torch.Generator()
        generator.manual_seed(self.seed + self._current_epoch)

        all_indices = list(range(len(self.dataset)))
        if self.shuffle:
            perm = torch.randperm(len(all_indices), generator=generator).tolist()
            all_indices = [all_indices[i] for i in perm]

        return self._pack_samples(all_indices)

    def __iter__(self) -> Iterator[List[int]]:
        """Yield batches of indices."""
        batches = self._build_packs_for_epoch()
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        """Return total number of batches.

        Note: This is approximate since batch sizes depend on token distribution.
        """
        return len(self._build_packs_for_epoch())


class DistributedPackedBatchSampler(Sampler[List[int]]):
    """Shard packed batches across ranks.

    Every rank builds the same packed-batch list for a given epoch and then
    takes a non-overlapping strided subset: packs[rank::num_replicas].
    """

    def __init__(
        self,
        dataset,
        max_seq_len: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
    ):
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas - 1}], got {rank}")

        self.base_sampler = PackedBatchSampler(
            dataset=dataset,
            max_seq_len=max_seq_len,
            shuffle=shuffle,
            seed=seed,
        )
        self.num_replicas = num_replicas
        self.rank = rank

    def set_epoch(self, epoch: int):
        self.base_sampler.set_epoch(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        packs = self.base_sampler._build_packs_for_epoch()
        for i in range(self.rank, len(packs), self.num_replicas):
            yield packs[i]

    def __len__(self) -> int:
        packs = len(self.base_sampler)
        return int(math.ceil(packs / self.num_replicas))


def packed_collate_fn(batch_data: List[dict]) -> dict:
    """Collate packed samples by concatenating valid sequence chunks.

    This is true packing (no max-T padding): all samples are concatenated along
    temporal dimension and returned as one packed sequence (B=1). Explicit
    metadata vectors are emitted for mask construction.

    Args:
        batch_data: List of sample dicts from dataset. Each dict should have:
            - latents: (C, T, H, W)
            - actions: (C, T, N, 1)
            - actions_mask: (C, T, N, 1)
            - text_emb: (512, dim)

    Returns:
        Collated batch dict with:
        - latents: (1, C, T_video_total, H, W)
        - actions: (1, C, T_action_total, N, 1)
        - actions_mask: (1, C, T_action_total, N, 1)
        - text_emb: (1, text_total, dim)
        - video_seq_ids: (T_video_total,)
        - video_frame_ids: (T_video_total,)
        - action_seq_ids: (T_action_total,)
        - action_frame_ids: (T_action_total,)
        - text_seq_ids: (text_total,)
        - video_seq_ids_bf: (1, T_video_total)
        - video_frame_ids_bf: (1, T_video_total)
        - action_seq_ids_bf: (1, T_action_total)
        - action_frame_ids_bf: (1, T_action_total)
        - text_seq_ids_bf: (1, text_total)
        - episode_ids: list of episode indices for logging
    """
    if not batch_data:
        raise ValueError("Empty batch")

    latents_list = []
    actions_list = []
    action_masks_list = []
    text_emb_list = []

    video_seq_ids = []
    video_frame_ids = []
    action_seq_ids = []
    action_frame_ids = []
    text_seq_ids = []

    episode_ids = []

    for idx, sample in enumerate(batch_data):
        latents = sample['latents']  # (C, T_v, H, W)
        actions = sample['actions']  # (C, T_a, N, 1)
        actions_mask = sample['actions_mask']  # (C, T_a, N, 1)
        text_emb = sample['text_emb']  # (512, dim)

        latents_list.append(latents)
        actions_list.append(actions)
        action_masks_list.append(actions_mask)
        text_emb_list.append(text_emb)

        t_video = int(latents.shape[1])
        t_action = int(actions.shape[1])
        t_text = int(text_emb.shape[0])

        video_seq_ids.append(torch.full((t_video,), idx, dtype=torch.long))
        video_frame_ids.append(torch.arange(t_video, dtype=torch.long))

        action_seq_ids.append(torch.full((t_action,), idx, dtype=torch.long))
        action_frame_ids.append(torch.arange(t_action, dtype=torch.long))

        text_seq_ids.append(torch.full((t_text,), idx, dtype=torch.long))
        episode_ids.append(sample.get('episode_index', idx))

    # True packing: concatenate valid chunks directly along temporal axis, then
    # add a singleton batch dim for model compatibility.
    collated_latents = torch.cat(latents_list, dim=1).unsqueeze(0)
    collated_actions = torch.cat(actions_list, dim=1).unsqueeze(0)
    collated_masks = torch.cat(action_masks_list, dim=1).unsqueeze(0)

    # Text is concatenated similarly to support packed cross-attention.
    collated_text_embs = torch.cat(text_emb_list, dim=0).unsqueeze(0)

    video_seq_ids_flat = torch.cat(video_seq_ids, dim=0)
    video_frame_ids_flat = torch.cat(video_frame_ids, dim=0)
    action_seq_ids_flat = torch.cat(action_seq_ids, dim=0)
    action_frame_ids_flat = torch.cat(action_frame_ids, dim=0)
    text_seq_ids_flat = torch.cat(text_seq_ids, dim=0)

    return {
        'latents': collated_latents,
        'actions': collated_actions,
        'actions_mask': collated_masks,
        'text_emb': collated_text_embs,
        'video_seq_ids': video_seq_ids_flat,
        'video_frame_ids': video_frame_ids_flat,
        'action_seq_ids': action_seq_ids_flat,
        'action_frame_ids': action_frame_ids_flat,
        'text_seq_ids': text_seq_ids_flat,
        'video_seq_ids_bf': video_seq_ids_flat.unsqueeze(0),
        'video_frame_ids_bf': video_frame_ids_flat.unsqueeze(0),
        'action_seq_ids_bf': action_seq_ids_flat.unsqueeze(0),
        'action_frame_ids_bf': action_frame_ids_flat.unsqueeze(0),
        'text_seq_ids_bf': text_seq_ids_flat.unsqueeze(0),
        'episode_ids': episode_ids,
        'num_samples': len(batch_data),
    }
