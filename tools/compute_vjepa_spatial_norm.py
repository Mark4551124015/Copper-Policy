#!/usr/bin/env python3
"""Compute channel mean and one global RMS scale for V-JEPA spatial tokens.

V-JEPA outputs all-spatial tokens [T,N,D] with no CLS or register tokens,
so every token contributes directly.  Two-pass over mmap-backed .npy files.

Usage:
    python tools/compute_vjepa_spatial_norm.py \
        --vjepa-root lerobot/datasets_libero \
        --teacher-dim 1024
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing as mp
import os
import struct
from pathlib import Path

import numpy as np
from tqdm import tqdm


def discover_vjepa_roots(root: Path, vjepa_subdir: str) -> list[Path]:
    if (root / "chunk-000").exists() or any(root.glob("chunk-*")):
        return [root]
    direct_subdir = root / vjepa_subdir
    if direct_subdir.is_dir():
        return [direct_subdir]
    if root.name == vjepa_subdir and root.exists():
        return [root]
    suffix = Path(vjepa_subdir).parts
    roots = sorted(
        path.resolve()
        for path in root.rglob(suffix[-1])
        if path.is_dir() and tuple(path.parts[-len(suffix):]) == suffix
    )
    if roots:
        return roots
    return [root]


def iter_prefixes(vjepa_roots: list[Path], video_key: str | None = None):
    pattern = "chunk-*/*/episode_*.vjepa2_teacher.latent.npy"
    for vjepa_root in vjepa_roots:
        for latent_path in sorted(vjepa_root.glob(pattern)):
            if video_key is not None and latent_path.parent.name != video_key:
                continue
            prefix = latent_path.with_suffix("")
            if prefix.name.endswith(".latent"):
                prefix = prefix.with_name(prefix.name[: -len(".latent")])
            meta_path = Path(str(prefix) + ".meta.json")
            if meta_path.exists():
                yield prefix, latent_path, meta_path


_PASS2_MEAN: np.ndarray | None = None


def _load_latent_checked(latent_path: Path, teacher_dim: int) -> np.ndarray:
    latent = np.load(latent_path, mmap_mode="r")
    if latent.ndim != 3:
        raise ValueError(f"Expected [T,N,D] latent, got {latent.shape} from {latent_path}")
    if latent.shape[-1] != teacher_dim:
        raise ValueError(f"{latent_path} feature dim {latent.shape[-1]} != expected {teacher_dim}")
    return latent


def _pass1_file_stats(args: tuple[Path, int]) -> tuple[np.ndarray, int]:
    latent_path, teacher_dim = args
    latent = _load_latent_checked(latent_path, teacher_dim)
    channel_sum = latent.astype(np.float64, copy=False).sum(axis=(0, 1))
    count_tokens = int(latent.shape[0] * latent.shape[1])
    return channel_sum, count_tokens


def _init_pass2_worker(mean: np.ndarray) -> None:
    global _PASS2_MEAN
    _PASS2_MEAN = mean


def _pass2_file_stats(args: tuple[Path, int]) -> float:
    latent_path, teacher_dim = args
    latent = _load_latent_checked(latent_path, teacher_dim)
    assert _PASS2_MEAN is not None
    diff = latent.astype(np.float64, copy=False) - _PASS2_MEAN.reshape(1, 1, -1)
    return float(np.square(diff).sum())


def _pool_imap(pool, fn, items, *, desc: str, total: int):
    for out in tqdm(pool.imap_unordered(fn, items), total=total, desc=desc):
        yield out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute channel mean and one global RMS scale for V-JEPA spatial tokens. "
            "The scale matches normalization: y = (x - channel_mean) / global_scale."
        )
    )
    parser.add_argument(
        "--vjepa-root",
        type=Path,
        default=Path("lerobot/datasets_libero"),
        help=(
            "Either a dataset family root containing */latents/VJEPA, "
            "or one concrete latents/VJEPA root."
        ),
    )
    parser.add_argument("--vjepa-subdir", default="latents/VJEPA")
    parser.add_argument("--video-key", default=None, help="Optional single camera/view directory to include.")
    parser.add_argument("--teacher-dim", type=int, default=1024, help="Expected V-JEPA feature dimension.")
    parser.add_argument("--limit-files", type=int, default=None, help="Debug limit over cache files.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of worker processes for file-level reduction. Use >1 to parallelize over cache files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "JSON output path. Defaults to <vjepa-root>/vjepa_spatial_norm.json "
            "for full runs; debug --limit-files runs only write when this is set."
        ),
    )
    args = parser.parse_args()

    vjepa_roots = discover_vjepa_roots(args.vjepa_root, args.vjepa_subdir)
    prefixes = list(iter_prefixes(vjepa_roots, args.video_key))
    if args.limit_files is not None:
        prefixes = prefixes[: args.limit_files]
    if not prefixes:
        roots_text = ", ".join(str(path) for path in vjepa_roots)
        raise FileNotFoundError(f"No V-JEPA teacher cache files found under: {roots_text}")
    if args.num_workers <= 0:
        args.num_workers = max(1, os.cpu_count() or 1)
    file_jobs = [(latent_path, args.teacher_dim) for _prefix, latent_path, _meta_path in prefixes]

    # Pass 1: channel mean
    count_tokens = 0
    channel_sum = np.zeros((args.teacher_dim,), dtype=np.float64)

    if args.num_workers == 1:
        for item in tqdm(file_jobs, desc="Pass 1/2 (mean)"):
            file_sum, file_count = _pass1_file_stats(item)
            channel_sum += file_sum
            count_tokens += file_count
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.num_workers) as pool:
            for file_sum, file_count in _pool_imap(
                pool,
                _pass1_file_stats,
                file_jobs,
                desc="Pass 1/2 (mean)",
                total=len(file_jobs),
            ):
                channel_sum += file_sum
                count_tokens += file_count

    mean = channel_sum / float(count_tokens)

    # Pass 2: global RMS scale
    sq_sum = 0.0
    if args.num_workers == 1:
        _init_pass2_worker(mean)
        for item in tqdm(file_jobs, desc="Pass 2/2 (scale)"):
            sq_sum += _pass2_file_stats(item)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.num_workers, initializer=_init_pass2_worker, initargs=(mean,)) as pool:
            for file_sq_sum in _pool_imap(
                pool,
                _pass2_file_stats,
                file_jobs,
                desc="Pass 2/2 (scale)",
                total=len(file_jobs),
            ):
                sq_sum += file_sq_sum

    scale = math.sqrt(sq_sum / float(count_tokens * args.teacher_dim))
    mean_f32 = [float(v) for v in mean.astype(np.float32)]
    mean_b64 = base64.b64encode(struct.pack(f"<{len(mean_f32)}f", *mean_f32)).decode("ascii")

    result = {
        "files": len(prefixes),
        "vjepa_roots": [str(path) for path in vjepa_roots],
        "tokens": count_tokens,
        "teacher_dim": args.teacher_dim,
        "global_scale": scale,
        "mean_b64": mean_b64,
    }

    print("vjepa_roots:")
    for path in result["vjepa_roots"]:
        print(f"  {path}")
    print(f"files: {result['files']}")
    print(f"tokens: {result['tokens']}")
    print(f"teacher_dim: {result['teacher_dim']}")
    print(f"VJEPA_SPATIAL_GLOBAL_SCALE = {scale!r}")
    print("_VJEPA_SPATIAL_MEAN_B64 = (")
    for i in range(0, len(mean_b64), 100):
        print(f'    "{mean_b64[i:i + 100]}"')
    print(")")

    output = args.output
    if output is None and args.limit_files is None:
        output = args.vjepa_root / "vjepa_spatial_norm.json"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote: {output}")


if __name__ == "__main__":
    main()
