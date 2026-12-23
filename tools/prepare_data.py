"""Fetch and validate the four original LIBERO LeRobot v2.1 suites."""
import argparse
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

DATASET = "yuanty/LIBERO-fastwam"
REVISION = "ee018b997c430bb12b5bf3c892d744798c5a2f91"
SUITES = {
    "libero_10": (388, 104280),
    "libero_goal": (433, 52895),
    "libero_object": (457, 67309),
    "libero_spatial": (434, 53229),
}
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def validate(root: Path, suite: str):
    info = json.loads((root / "meta/info.json").read_text())
    episodes, frames = SUITES[suite]
    if (
        info["codebase_version"] != "v2.1"
        or (info["total_episodes"], info["total_frames"]) != (episodes, frames)
        or info["fps"] != 20
        or any(info["features"].get(camera, {}).get("dtype") != "video" for camera in CAMERAS)
    ):
        raise ValueError(f"Unexpected LIBERO v2.1 metadata in {root}")
    for relative in ("meta/tasks.jsonl", "meta/episodes.jsonl", "meta/episodes_stats.jsonl", "data", "videos"):
        if not (root / relative).exists():
            raise FileNotFoundError(root / relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("DATASET_DIR", "data/libero")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for suite in SUITES:
        name = f"{suite}_no_noops_lerobot"
        target = root / name
        if not target.exists() and not args.check_only:
            archive = hf_hub_download(DATASET, f"{name}.tar.gz", repo_type="dataset", revision=REVISION)
            with TemporaryDirectory(dir=root, prefix=".extract-") as staging:
                with tarfile.open(archive) as source:
                    source.extractall(staging, filter="data")
                extracted = Path(staging) / name
                validate(extracted, suite)
                extracted.rename(target)
        validate(target, suite)
        print(f"{suite}: verified v2.1 metadata and input paths")


if __name__ == "__main__":
    main()
