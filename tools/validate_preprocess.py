#!/usr/bin/env python3
"""Validate the LIBERO LMDB, text and V-JEPA cache layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def dataset_dirs(root: Path) -> list[Path]:
    return sorted(
        path.parent.parent
        for path in root.rglob("meta/info.json")
        if path.parent.name == "meta"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/libero"))
    args = parser.parse_args()
    root = args.dataset_dir.expanduser().resolve()
    subsets = dataset_dirs(root)
    if not subsets:
        raise SystemExit(f"No LeRobot datasets under {root}")

    missing: list[Path] = []
    empty_emb = root / "empty_emb.pt"
    if not empty_emb.is_file():
        missing.append(empty_emb)
    vjepa_norm = root / "vjepa_spatial_norm.json"
    if not vjepa_norm.is_file():
        missing.append(vjepa_norm)

    expected_lmdb = expected_vjepa = 0
    incompatible = []
    for subset in subsets:
        info = json.loads((subset / "meta" / "info.json").read_text(encoding="utf-8"))
        episodes = [
            json.loads(line) for line in (subset / "meta/episodes.jsonl").read_text().splitlines()
            if line.strip()
        ]
        chunks_size = int(info["chunks_size"])
        video_keys = [
            key for key, value in info["features"].items()
            if isinstance(value, dict) and value.get("dtype") == "video"
        ]
        text_index = subset / "text_emb" / "T5" / "index.json"
        if not text_index.is_file():
            missing.append(text_index)

        for episode in episodes:
            episode_index = int(episode["episode_index"])
            length = int(episode["length"])
            chunk = episode_index // chunks_size
            for video_key in video_keys:
                expected_lmdb += 1
                expected_vjepa += 1
                prefix = f"episode_{episode_index:06d}"
                lmdb = subset / "lmdb" / f"chunk-{chunk:03d}" / video_key / f"{prefix}.frames_jpeg.lmdb"
                teacher_prefix = (
                    subset / "latents" / "VJEPA" / f"chunk-{chunk:03d}" / video_key
                    / f"{prefix}.vjepa2_teacher"
                )
                if not lmdb.is_dir():
                    missing.append(lmdb)
                features, frame_ids, metadata = (
                    Path(f"{teacher_prefix}{suffix}")
                    for suffix in (".latent.npy", ".frame_ids.npy", ".meta.json")
                )
                missing_paths = [path for path in (features, frame_ids, metadata) if not path.is_file()]
                if missing_paths:
                    missing.extend(missing_paths)
                    continue
                meta = json.loads(metadata.read_text())
                expected = {
                    "pair_mode": "prev_or_self",
                    "encode_mode": "selfpair",
                    "frame_source": "video",
                    "model_name": "vjepa2_1_vit_large_384",
                    "dtype": "torch.bfloat16",
                    "input_hw": [224, 224],
                    "max_encode_frames": 64,
                }
                if any(meta.get(key) != value for key, value in expected.items()):
                    incompatible.append(str(metadata))
                    continue
                ids = np.arange(length, dtype=np.int64)
                array = np.load(features, mmap_mode="r")
                if (
                    array.shape != (length, 196, 1024)
                    or array.dtype != np.float16
                    or not np.array_equal(np.load(frame_ids), ids)
                    or not np.array_equal(meta.get("tail_frame_ids"), ids)
                    or not np.array_equal(meta.get("prev_frame_ids"), np.maximum(ids - 1, 0))
                    or not np.isfinite(array[[0, -1]]).all()
                ):
                    incompatible.append(str(features))

    if incompatible:
        raise SystemExit(
            f"{len(incompatible)} incompatible V-JEPA episode/view caches. "
            f"First: {incompatible[0]}. Rebuild with the release preprocessing settings."
        )

    if missing:
        preview = "\n".join(f"  {path}" for path in missing[:20])
        remaining = len(missing) - min(len(missing), 20)
        if remaining:
            preview += f"\n  ... and {remaining} more"
        raise SystemExit(f"LIBERO preprocessing incomplete: {len(missing)} missing assets\n{preview}")

    print(
        f"LIBERO preprocessing complete: {len(subsets)} subsets, "
        f"{expected_lmdb} LMDB episode/views, {expected_vjepa} V-JEPA episode/views."
    )


if __name__ == "__main__":
    main()
