"""Validate the 50 clean RoboTwin v2.1 subsets and the V-JEPA teacher cache."""
import argparse
import json
from pathlib import Path

import numpy as np

CAMERAS = {
    "observation.images.cam_high": (256, 320),
    "observation.images.cam_left_wrist": (128, 160),
    "observation.images.cam_right_wrist": (128, 160),
}


def require(condition, location):
    if not condition:
        raise ValueError(f"Invalid RoboTwin input or cache: {location}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--raw", action="store_true", help="Check the v2.1 dataset without caches")
    args = parser.parse_args()
    root = args.dataset_root
    subsets = sorted(root.glob("*/*/meta/info.json"))
    require(len(subsets) == 50 and all(p.parent.parent.name == "aloha-agilex_clean_50" for p in subsets), root)
    count = tokens = 0
    for path in subsets:
        subset = path.parent.parent
        info = json.loads(path.read_text())
        require(info["codebase_version"] == "v2.1" and info["fps"] == 30, path)
        require(info["features"]["action"]["shape"] == [14], path)
        episodes = [json.loads(line) for line in (subset / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
        require(len(episodes) == 50, path)
        if not args.raw:
            require((subset / "text_emb/T5/index.json").is_file(), subset)
        for episode in episodes:
            idx = episode["episode_index"]
            chunk = f"chunk-{idx // info['chunks_size']:03d}"
            name = f"episode_{idx:06d}"
            require((subset / "data" / chunk / f"{name}.parquet").is_file(), f"{subset}/{name}.parquet")
            for camera, (height, width) in CAMERAS.items():
                require((subset / "videos" / chunk / camera / f"{name}.mp4").is_file(), f"{subset}/{camera}/{name}.mp4")
                if args.raw:
                    continue
                lmdb = subset / "lmdb" / chunk / camera / f"{name}.frames_jpeg.lmdb"
                require((lmdb / "data.mdb").is_file(), lmdb)
                prefix = subset / "latents/VJEPA" / chunk / camera / f"{name}.vjepa2_teacher"
                array = np.load(f"{prefix}.latent.npy", mmap_mode="r")
                ids = np.arange(episode["length"])
                meta = json.loads(Path(f"{prefix}.meta.json").read_text())
                expected = {
                    "pair_mode": "single_frame", "encode_mode": "single_frame", "pair_frame_delta": 0,
                    "frame_source": "lmdb", "input_hw": [height, width], "dtype": "torch.bfloat16",
                    "max_encode_frames": 256, "model_name": "vjepa2_1_vit_large_384",
                }
                require(all(meta.get(key) == value for key, value in expected.items()), prefix)
                require(all(np.array_equal(values, ids) for values in (
                    np.load(f"{prefix}.frame_ids.npy"), meta["prev_frame_ids"], meta["tail_frame_ids"],
                )), prefix)
                n = height // 16 * (width // 16)
                require(array.shape == (len(ids), n, 1024) and array.dtype == np.float16, prefix)
                require(np.isfinite(array[[0, -1]]).all(), prefix)
                tokens += len(ids) * n
                count += 1
    if not args.raw:
        norm = json.loads((root / "vjepa_spatial_norm.json").read_text())
        require(count == norm["files"] == 7500 and norm["tokens"] == tokens, root)
        require(np.isfinite(norm["global_scale"]) and norm["global_scale"] > 0, root)
        require((root / "empty_emb.pt").is_file(), root)
    print(f"Verified {len(subsets)} clean RoboTwin subsets, {count} V-JEPA view caches")


if __name__ == "__main__":
    main()
