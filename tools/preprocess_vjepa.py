from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import itertools
import shutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Optional, Tuple

import cv2
import lmdb
import numpy as np
import thop
import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm

from wan_va.modules.vjepa_hub import load_vjepa_model

ROBOTWIN_CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
DEFAULT_ROBOTWIN_OUTPUT_KEY = ROBOTWIN_CAMERA_KEYS[0]
LEGACY_VIEW_PRESET = "legacy"
LIBERO_VIEW_PRESET = "libero"
ROBOTWIN_VIEW_PRESET = "robotwin"
REALBOT_VIEW_PRESET = "realbot"
ROBOTWIN_PER_VIEW_RESIZE = {
    "observation.images.cam_high": (256, 320),
    "observation.images.cam_left_wrist": (128, 160),
    "observation.images.cam_right_wrist": (128, 160),
}
REALBOT_PER_VIEW_RESIZE = {
    "observation.images.front": (256, 320),
    "observation.images.right": (128, 160),
    "observation.images.left": (128, 160),
}
DATASET_VARIANT_ALIASES = {
    "mix": "mix",
    "mixed": "mix",
    "all": "mix",
    "both": "mix",
    "clean": "clean",
    "rand": "randomized",
    "random": "randomized",
    "randomized": "randomized",
}


def make_progress(*args, **kwargs):
    kwargs.setdefault("file", sys.stdout)
    kwargs.setdefault("dynamic_ncols", True)
    kwargs.setdefault("leave", True)
    return tqdm(*args, **kwargs)


def parse_args():
    p = argparse.ArgumentParser(
        description="Precompute V-JEPA 2.1 teacher features from LeRobot videos using torch.hub backbones."
    )
    p.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="A LeRobot dataset root, or a parent directory containing multiple LeRobot-format subsets.",
    )
    p.add_argument(
        "--output_root",
        type=str,
        default=None,
        help=(
            "Single dataset: output directory. Multi-subset: parent output directory; "
            "subset-relative paths are mirrored under it. Default writes into each subset under latents/VJEPA."
        ),
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="vjepa2_1_vit_large_384",
        choices=[
            "vjepa2_1_vit_base_384",
            "vjepa2_1_vit_large_384",
            "vjepa2_1_vit_giant_384",
            "vjepa2_1_vit_gigantic_384",
        ],
    )
    p.add_argument("--device", type=str, default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7",
                   help="GPU device(s), comma-separated for multi-GPU, e.g. 'cuda:0,cuda:1,cuda:2,cuda:3'.")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--target_fps", type=float, default=None)
    p.add_argument(
        "--encode_mode",
        type=str,
        default="pair",
        choices=["pair", "selfpair", "single_frame"],
        help=(
            "'pair' keeps the original V-JEPA fixed-delta 2-frame clips. "
            "'selfpair' builds legacy-compatible (prev_or_self, current) clips while keeping direct resize. "
            "'single_frame' encodes every sampled frame independently with T=1."
        ),
    )
    p.add_argument(
        "--pair_frame_delta",
        type=int,
        default=4,
        help=(
            "Temporal gap between the two frames encoded by each V-JEPA sample. "
            "pair_frame_delta=4 builds pairs like (0,4),(1,5),(2,6),... "
            "Ignored when --encode_mode=single_frame or --encode_mode=selfpair."
        ),
    )
    p.add_argument(
        "--frame_source",
        type=str,
        default="auto",
        choices=["auto", "video", "lmdb"],
        help=(
            "Input frame source. "
            "'video' decodes mp4, "
            "'lmdb' reads precomputed JPEG-frame LMDB caches, "
            "'auto' prefers LMDB and falls back to mp4 when cached frames are unavailable."
        ),
    )
    p.add_argument(
        "--lmdb_root",
        type=str,
        default=None,
        help=(
            "Optional LMDB root. Single dataset: concrete lmdb directory. "
            "Multi-subset: parent directory and subset-relative paths are mirrored under it. "
            "Default reads from each subset under lmdb/."
        ),
    )
    p.add_argument(
        "--view_layout",
        type=str,
        default="per_view",
        choices=["per_view", "robotwin"],
        help=(
            "Legacy compatibility flag. All processing now goes through per-view caching. "
            "Use --view_preset robotwin to select RobotWin per-camera sizes."
        ),
    )
    p.add_argument(
        "--view_preset",
        type=str,
        default=LEGACY_VIEW_PRESET,
        choices=[LEGACY_VIEW_PRESET, LIBERO_VIEW_PRESET, ROBOTWIN_VIEW_PRESET, REALBOT_VIEW_PRESET],
        help=(
            "Per-view resize preset. "
            "'legacy' keeps the old per_view default, "
            "'libero' uses 224x224 for every view, "
            "'robotwin' uses cam_high=256x320 and wrist cams=128x160."
        ),
    )
    p.add_argument(
        "--resize_hw",
        type=str,
        default=None,
        help=(
            "Optional global override H,W applied to every per-view stream. "
            "If omitted, the selected --view_preset determines each camera size."
        ),
    )
    p.add_argument(
        "--max_encode_frames",
        type=int,
        default=256,
        help="Maximum number of frame pairs to encode per forward pass on each GPU.",
    )
    p.add_argument("--num_workers", type=int, default=1,
                   help="Parallel CPU workers for video decode, sampling, resize, and pair building.")
    p.add_argument("--prefetch_factor", type=int, default=2,
                   help="Maximum in-flight decode jobs is num_workers * prefetch_factor.")
    p.add_argument("--worker_start_method", type=str, default="spawn", choices=["spawn", "fork", "forkserver"],
                   help="Multiprocessing start method for CPU workers. Use spawn to avoid CUDA fork issues.")
    p.add_argument("--video_backend", type=str, default="auto", choices=["auto", "cv2", "ffmpeg"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--streaming", action="store_true",
                   help="Overlap bounded CPU preparation with encoding on each GPU; identical preprocessing.")
    p.add_argument("--limit_tasks", type=int, default=None,
                   help="Limit pending episode/views for a smoke run; does not change cached frame sampling.")
    p.add_argument("--skip_bad_videos", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--test_episode_index", type=int, default=None)
    p.add_argument("--test_video_key", type=str, default=None)
    p.add_argument(
        "--dataset_variant",
        type=str,
        default="mix",
        choices=["mix", "clean", "randomized"],
        help="Filter multi-level dataset roots by variant directory keyword.",
    )
    return p.parse_args()


def parse_devices(devices_str: str) -> list[torch.device]:
    return [torch.device(d.strip()) for d in devices_str.split(",") if d.strip()]


def to_torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def discover_lerobot_dataset_dirs(root: str) -> list[str]:
    root_path = Path(root).expanduser().resolve()
    if (root_path / "meta" / "info.json").is_file():
        return [str(root_path)]

    dataset_dirs = []
    for info_path in root_path.rglob("info.json"):
        if info_path.parent.name == "meta":
            dataset_dirs.append(str(info_path.parent.parent.resolve()))
    return sorted(set(dataset_dirs))


def _normalize_dataset_variant(value: str) -> str:
    return DATASET_VARIANT_ALIASES[str(value or "mix").strip().lower()]


def _dataset_dir_matches_variant(dataset_dir: str, variant: str) -> bool:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return True
    lowered = Path(dataset_dir).name.lower()
    if normalized == "clean":
        return "clean" in lowered
    return "randomized" in lowered or "random" in lowered


def filter_dataset_dirs_by_variant(dataset_dirs: list[str], variant: str) -> list[str]:
    normalized = _normalize_dataset_variant(variant)
    if normalized == "mix":
        return dataset_dirs
    selected = [dataset_dir for dataset_dir in dataset_dirs if _dataset_dir_matches_variant(dataset_dir, normalized)]
    if not selected:
        raise ValueError(f"dataset_variant={normalized!r} matched no datasets under the provided root.")
    return selected


def resolve_total_episodes(dataset_dir: str, info: dict) -> int:
    total_episodes = int(info["total_episodes"])
    episodes_jsonl = Path(dataset_dir) / "meta" / "episodes.jsonl"
    if episodes_jsonl.exists():
        return min(total_episodes, len(load_jsonl(str(episodes_jsonl))))
    return total_episodes


def resolve_dataset_output_root(
    dataset_dir: str,
    input_root: str,
    output_root: Optional[str],
    num_datasets: int,
    default_leaf: str,
) -> str:
    dataset_path = Path(dataset_dir).resolve()
    if output_root is None:
        return str(dataset_path / default_leaf)

    output_path = Path(output_root).expanduser().resolve()
    if num_datasets <= 1:
        return str(output_path)

    input_path = Path(input_root).expanduser().resolve()
    try:
        rel = dataset_path.relative_to(input_path)
    except ValueError:
        rel = Path(dataset_path.name)
    return str(output_path / rel / default_leaf)


def parse_fraction(value: Optional[str]) -> float:
    if value is None or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except Exception:
        try:
            return float(value)
        except Exception:
            return 0.0


def ffprobe_video(video_path: str):
    if shutil.which("ffprobe") is None:
        # Minimal uv environments ship FFmpeg through imageio, without ffprobe.
        # PyAV reads only stream metadata here; decoding below remains FFmpeg.
        import av
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 0)
            duration = float(stream.duration * stream.time_base) if stream.duration is not None else 0.0
            return stream.width, stream.height, fps, stream.frames, duration
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-of", "json", video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    s = data["streams"][0]
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    fps = parse_fraction(s.get("avg_frame_rate"))
    if fps <= 0:
        fps = parse_fraction(s.get("r_frame_rate"))
    nb_frames_raw = s.get("nb_frames")
    try:
        nb_frames = int(nb_frames_raw) if nb_frames_raw not in (None, "N/A") else 0
    except Exception:
        nb_frames = 0
    duration_raw = s.get("duration")
    try:
        duration = float(duration_raw) if duration_raw not in (None, "N/A") else 0.0
    except Exception:
        duration = 0.0
    return width, height, fps, nb_frames, duration


def read_video_rgb_cv2(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"Empty video: {video_path}")
    return np.stack(frames, axis=0), fps


def read_video_rgb_ffmpeg(video_path: str):
    width, height, fps, _nb_frames, _duration = ffprobe_video(video_path)
    executable = shutil.which("ffmpeg")
    if executable is None:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [executable, "-v", "error", "-nostdin", "-threads", "1", "-i", video_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    raw = result.stdout
    frame_bytes = width * height * 3
    usable = (len(raw) // frame_bytes) * frame_bytes
    raw = raw[:usable]
    n = len(raw) // frame_bytes
    if n == 0:
        raise RuntimeError(f"Decoded zero frames: {video_path}")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(n, height, width, 3).copy()
    return frames, fps


def read_video_rgb(video_path: str, backend: str):
    if backend in ("auto", "cv2"):
        try:
            return read_video_rgb_cv2(video_path)
        except Exception:
            if backend == "cv2":
                raise
    return read_video_rgb_ffmpeg(video_path)


def sample_frame_ids(video_len: int, ori_fps: float, target_fps: Optional[float]):
    if video_len <= 0:
        return np.asarray([], dtype=np.int64)
    if target_fps is None or target_fps <= 0 or ori_fps <= 0 or target_fps >= ori_fps:
        return np.arange(video_len, dtype=np.int64)
    step = ori_fps / target_fps
    rel = np.arange(0.0, video_len, step, dtype=np.float64)
    ids = np.clip(np.round(rel).astype(np.int64), 0, video_len - 1)
    return np.unique(ids)


def default_resize_hw(model_name: str) -> tuple[int, int]:
    del model_name
    return (128, 128)  # patch=16, 128x128 -> 8x8=64 spatial tokens per view


def normalize_view_args(args):
    layout = str(args.view_layout or "per_view").strip().lower()
    preset = str(args.view_preset or LEGACY_VIEW_PRESET).strip().lower()
    if layout == "robotwin":
        if preset not in {LEGACY_VIEW_PRESET, ROBOTWIN_VIEW_PRESET}:
            raise ValueError(
                "view_layout='robotwin' is a compatibility alias and cannot be combined with "
                f"view_preset={preset!r}. Use view_layout='per_view' with the desired preset."
            )
        preset = ROBOTWIN_VIEW_PRESET
        layout = "per_view"
    if layout != "per_view":
        raise ValueError(f"Unsupported normalized view_layout={layout!r}")
    args.view_layout = layout
    args.view_preset = preset
    return args


def resolve_resize_hw_for_video_key(model_name: str, video_key: str, view_preset: str) -> tuple[int, int]:
    preset = str(view_preset or LEGACY_VIEW_PRESET).strip().lower()
    if preset == LIBERO_VIEW_PRESET:
        return (224, 224)
    if preset == ROBOTWIN_VIEW_PRESET:
        try:
            return ROBOTWIN_PER_VIEW_RESIZE[video_key]
        except KeyError as exc:
            raise ValueError(
                f"robotwin preset has no resize rule for video_key={video_key!r}. "
                f"Expected one of: {sorted(ROBOTWIN_PER_VIEW_RESIZE)}"
            ) from exc
    if preset == REALBOT_VIEW_PRESET:
        try:
            return REALBOT_PER_VIEW_RESIZE[video_key]
        except KeyError as exc:
            raise ValueError(
                f"realbot preset has no resize rule for video_key={video_key!r}. "
                f"Expected one of: {sorted(REALBOT_PER_VIEW_RESIZE)}"
            ) from exc
    return default_resize_hw(model_name)


def parse_resize_hw(value: Optional[str], default_hw: tuple[int, int]) -> Tuple[int, int]:
    if value is None:
        return default_hw
    h, w = value.split(",")
    return int(h), int(w)


def resize_frames_direct(frames: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    return np.stack([cv2.resize(f, (out_w, out_h), interpolation=cv2.INTER_LINEAR) for f in frames], axis=0)


def resize_then_center_crop(frames: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h0, w0 = frames.shape[1], frames.shape[2]
    scale = max(out_h / h0, out_w / w0)
    rh, rw = int(round(h0 * scale)), int(round(w0 * scale))
    resized = np.stack([cv2.resize(f, (rw, rh), interpolation=cv2.INTER_LINEAR) for f in frames], axis=0)
    top = max((rh - out_h) // 2, 0)
    left = max((rw - out_w) // 2, 0)
    return resized[:, top:top + out_h, left:left + out_w, :]


def build_fixed_delta_pairs(
    frames: np.ndarray,
    frame_ids: np.ndarray,
    pair_frame_delta: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frames.ndim != 4 or frames.shape[0] <= 0:
        raise ValueError(f"Expected frames [T,H,W,3] with T>0, got {frames.shape}")
    if frame_ids.ndim != 1 or int(frame_ids.shape[0]) != int(frames.shape[0]):
        raise ValueError(
            f"frame_ids must be [T] aligned with frames, got frame_ids={frame_ids.shape}, frames={frames.shape}"
        )
    if pair_frame_delta <= 0:
        raise ValueError(f"pair_frame_delta must be positive, got {pair_frame_delta}")
    if int(frames.shape[0]) <= int(pair_frame_delta):
        raise ValueError(
            f"Need more than pair_frame_delta frames to build V-JEPA pairs, got T={frames.shape[0]}, "
            f"pair_frame_delta={pair_frame_delta}"
        )

    anchor_ids = np.arange(int(frames.shape[0]) - int(pair_frame_delta), dtype=np.int64)
    tail_ids = anchor_ids + int(pair_frame_delta)
    pairs = np.stack([frames[anchor_ids], frames[tail_ids]], axis=1)
    return pairs, np.asarray(frame_ids[anchor_ids], dtype=np.int64), np.asarray(frame_ids[tail_ids], dtype=np.int64)


def build_prev_or_self_pairs(
    frames: np.ndarray,
    frame_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frames.ndim != 4 or frames.shape[0] <= 0:
        raise ValueError(f"Expected frames [T,H,W,3] with T>0, got {frames.shape}")
    if frame_ids.ndim != 1 or int(frame_ids.shape[0]) != int(frames.shape[0]):
        raise ValueError(
            f"frame_ids must be [T] aligned with frames, got frame_ids={frame_ids.shape}, frames={frames.shape}"
        )

    prev_ids = np.maximum(np.arange(int(frames.shape[0]), dtype=np.int64) - 1, 0)
    pairs = np.stack([frames[prev_ids], frames], axis=1)
    return np.asarray(frame_ids[prev_ids], dtype=np.int64), np.asarray(frame_ids, dtype=np.int64), pairs


def build_single_frame_clips(
    frames: np.ndarray,
    frame_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frames.ndim != 4 or frames.shape[0] <= 0:
        raise ValueError(f"Expected frames [T,H,W,3] with T>0, got {frames.shape}")
    if frame_ids.ndim != 1 or int(frame_ids.shape[0]) != int(frames.shape[0]):
        raise ValueError(
            f"frame_ids must be [T] aligned with frames, got frame_ids={frame_ids.shape}, frames={frames.shape}"
        )
    clips = frames[:, None, :, :, :]
    ids = np.asarray(frame_ids, dtype=np.int64)
    return clips, ids, ids


def build_video_path(dataset_dir, episode_index, chunks_size, video_key):
    episode_chunk = episode_index // chunks_size
    return os.path.join(dataset_dir, f"videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")


def build_frames_paths(frames_root: str, episode_index: int, chunks_size: int, video_key: str):
    frames_chunk_dir = os.path.join(frames_root, f"chunk-{episode_index // chunks_size:03d}", video_key)
    frames_prefix = os.path.join(frames_chunk_dir, f"episode_{episode_index:06d}")
    return {
        "frames_chunk_dir": frames_chunk_dir,
        "frames_lmdb": frames_prefix + ".frames_jpeg.lmdb",
    }


def build_teacher_paths(output_root: str, episode_index: int, chunks_size: int, video_key: str):
    chunk_dir = os.path.join(output_root, f"chunk-{episode_index // chunks_size:03d}", video_key)
    prefix = os.path.join(chunk_dir, f"episode_{episode_index:06d}")
    return {
        "chunk_dir": chunk_dir,
        "latent": prefix + ".vjepa2_teacher.latent.npy",
        "frame_ids": prefix + ".vjepa2_teacher.frame_ids.npy",
        "meta": prefix + ".vjepa2_teacher.meta.json",
        "prepared_frames": prefix + ".prepared_frames.tmp.npy",
        "prepared_meta": prefix + ".prepared_frames.tmp.meta.json",
    }


def teacher_cache_exists(paths: dict[str, str]) -> bool:
    return os.path.exists(paths["latent"]) and os.path.exists(paths["frame_ids"]) and os.path.exists(paths["meta"])


def prepared_tmp_exists(paths: dict[str, str]) -> bool:
    return os.path.exists(paths["prepared_frames"])


def cleanup_prepared_tmp(paths: dict[str, str]) -> None:
    for key in ("prepared_frames", "prepared_meta"):
        try:
            os.remove(paths[key])
        except FileNotFoundError:
            pass


def jpeg_frame_key(index: int) -> bytes:
    return f"frame/{index:08d}".encode("ascii")


def decode_jpeg_rgb(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def load_lmdb_jpeg_frames(lmdb_path: str) -> np.ndarray:
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, subdir=True)
    try:
        with env.begin(buffers=True) as txn:
            meta_bytes = txn.get(b"__meta__")
            if meta_bytes is None:
                raise RuntimeError(f"Missing LMDB frame metadata: {lmdb_path}")
            meta = json.loads(bytes(meta_bytes).decode("utf-8"))
            num_frames = int(meta["shape"][0])
            frames = []
            for idx in range(num_frames):
                payload = txn.get(jpeg_frame_key(idx))
                if payload is None:
                    raise RuntimeError(f"Missing frame {idx} in {lmdb_path}")
                frames.append(decode_jpeg_rgb(bytes(payload)))
    finally:
        env.close()
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def build_prepared_from_tmp(task: dict, target_fps: Optional[float]) -> dict:
    paths = task["paths"]
    frame_pairs = np.load(paths["prepared_frames"], mmap_mode="r")
    if frame_pairs.ndim != 5 or frame_pairs.shape[1] not in {1, 2} or frame_pairs.shape[-1] != 3:
        raise ValueError(
            f"Invalid prepared tmp shape {tuple(frame_pairs.shape)} for {paths['prepared_frames']}; "
            "expected [T,1|2,H,W,3]"
        )

    sampled_len = int(frame_pairs.shape[0])
    if os.path.exists(paths["prepared_meta"]):
        with open(paths["prepared_meta"], "r", encoding="utf-8") as f:
            payload = json.load(f)
        frame_ids = np.asarray(payload.get("anchor_frame_ids", payload["frame_ids"]), dtype=np.int64)
        tail_frame_ids = np.asarray(
            payload.get("tail_frame_ids", frame_ids + int(payload.get("pair_frame_delta", 1))),
            dtype=np.int64,
        )
        prev_frame_ids = np.asarray(
            payload.get("prev_frame_ids", payload.get("anchor_frame_ids", payload.get("prev_ids", frame_ids))),
            dtype=np.int64,
        )
        ori_fps = float(payload["ori_fps"])
        fps = float(payload["fps"])
        pair_frame_delta = int(payload.get("pair_frame_delta", 1))
        encode_mode = str(payload.get("encode_mode", "pair"))
        pair_mode = str(payload.get("pair_mode", "fixed_delta"))
    else:
        # Legacy tmp cache without sidecar metadata.
        # Do not read/decode mp4 again during resume; recover with synthetic ids.
        frame_ids = np.arange(sampled_len, dtype=np.int64)
        prev_frame_ids = np.maximum(np.arange(sampled_len, dtype=np.int64) - 1, 0)
        ori_fps = float(task["info_fps"])
        fps = float(target_fps if target_fps else ori_fps)
        pair_frame_delta = 1
        encode_mode = "pair"
        pair_mode = "fixed_delta"
        print(
            f"[WARN] legacy tmp without metadata: {paths['prepared_frames']}. "
            "Resuming with synthetic frame_ids [0..T-1]."
        )

    if int(frame_ids.shape[0]) != sampled_len or int(prev_frame_ids.shape[0]) != sampled_len:
        raise ValueError(
            f"Prepared tmp metadata mismatch for {paths['prepared_frames']}: "
            f"tmp T={sampled_len}, frame_ids T={int(frame_ids.shape[0])}, "
            f"prev_frame_ids T={int(prev_frame_ids.shape[0])}"
        )

    resized_shape = (
        sampled_len,
        int(frame_pairs.shape[2]),
        int(frame_pairs.shape[3]),
        int(frame_pairs.shape[4]),
    )
    return {
        **task,
        "prepared_frames_path": paths["prepared_frames"],
        "frame_ids": frame_ids,
        "tail_frame_ids": tail_frame_ids,
        "prev_frame_ids": prev_frame_ids,
        "pair_frame_delta": int(pair_frame_delta),
        "encode_mode": str(encode_mode),
        "pair_mode": str(pair_mode),
        "ori_fps": float(ori_fps),
        "fps": float(fps),
        "raw_shape": ("resumed_from_tmp",),
        "resized_shape": resized_shape,
        "frame_pairs_shape": tuple(frame_pairs.shape),
    }


def normalize_model_output(output) -> torch.Tensor:
    if torch.is_tensor(output):
        seq = output
    elif hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        seq = output.last_hidden_state
    elif isinstance(output, (tuple, list)) and output:
        seq = output[0]
    else:
        raise TypeError(f"Unsupported VJEPA output type: {type(output)}")

    if seq.ndim == 2:
        seq = seq.unsqueeze(1)
    elif seq.ndim > 3:
        seq = seq.reshape(seq.shape[0], -1, seq.shape[-1])
    if seq.ndim != 3:
        raise ValueError(f"Expected normalized VJEPA features [B,N,D], got {tuple(seq.shape)}")
    return seq


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device.type == "cpu" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cpu", dtype=dtype)
    return contextlib.nullcontext()


def encode_vjepa(
    model,
    frame_pairs: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    max_encode_frames: int,
) -> torch.Tensor:
    batch_size = max(1, int(max_encode_frames))
    seq_parts = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    with torch.inference_mode():
        for start in range(0, int(frame_pairs.shape[0]), batch_size):
            chunk = np.array(frame_pairs[start : start + batch_size], copy=True)
            x = torch.from_numpy(chunk).permute(0, 1, 4, 2, 3).float() / 255.0
            x = (x - mean) / std
            x = x.permute(0, 2, 1, 3, 4).contiguous().to(device=device, dtype=torch.float32)
            with autocast_context(device, dtype):
                out = model(x)
            seq_parts.append(normalize_model_output(out).detach().cpu())
            del x, out
    return torch.cat(seq_parts, dim=0)


# ---------------------------------------------------------------------------
# Phase 1: parallel CPU video preparation (matches DINO's prepare_video_task pattern)
# ---------------------------------------------------------------------------

def prepare_vjepa_task(
    task: dict,
    video_backend: str,
    target_fps: Optional[float],
    resize_hw: tuple[int, int],
    encode_mode: str,
    pair_frame_delta: int,
):
    final_h, final_w = tuple(task.get("resize_hw") or resize_hw)
    frame_source = str(task.get("frame_source") or "video")
    if frame_source == "lmdb":
        if target_fps is not None and target_fps > 0:
            raise ValueError(
                f"LMDB frame source does not support target_fps={target_fps}. "
                "Current LMDB caches do not store original frame_ids; use --target_fps unset or read from video."
            )
        frames_rgb = load_lmdb_jpeg_frames(task["frames_lmdb_path"])
        ori_fps = float(task["info_fps"])
        frame_ids = np.arange(len(frames_rgb), dtype=np.int64)
        sampled = frames_rgb
        resized = sampled
        if resized.shape[1] != final_h or resized.shape[2] != final_w:
            resized = resize_frames_direct(sampled, final_h, final_w)
        raw_shape = tuple(sampled.shape)
    else:
        video_path = task["video_path"]
        frames_rgb, cap_fps = read_video_rgb(video_path, backend=video_backend)
        ori_fps = cap_fps if cap_fps > 0 else float(task["info_fps"])
        frame_ids = sample_frame_ids(len(frames_rgb), ori_fps, target_fps)
        sampled = frames_rgb[frame_ids]
        resized = resize_frames_direct(sampled, final_h, final_w)
        raw_shape = tuple(sampled.shape)
    if encode_mode == "single_frame":
        frame_pairs, anchor_frame_ids, tail_frame_ids = build_single_frame_clips(
            resized,
            np.asarray(frame_ids, dtype=np.int64),
        )
        prev_frame_ids = np.asarray(anchor_frame_ids, dtype=np.int64)
        effective_pair_frame_delta = 0
        pair_mode = "single_frame"
    elif encode_mode == "selfpair":
        prev_frame_ids, anchor_frame_ids, frame_pairs = build_prev_or_self_pairs(
            resized,
            np.asarray(frame_ids, dtype=np.int64),
        )
        tail_frame_ids = np.asarray(anchor_frame_ids, dtype=np.int64)
        effective_pair_frame_delta = 0
        pair_mode = "prev_or_self"
    else:
        frame_pairs, anchor_frame_ids, tail_frame_ids = build_fixed_delta_pairs(
            resized,
            np.asarray(frame_ids, dtype=np.int64),
            pair_frame_delta,
        )
        prev_frame_ids = np.asarray(anchor_frame_ids, dtype=np.int64)
        effective_pair_frame_delta = int(pair_frame_delta)
        pair_mode = "fixed_delta"

    paths = task["paths"]
    os.makedirs(paths["chunk_dir"], exist_ok=True)
    np.save(paths["prepared_frames"], frame_pairs, allow_pickle=False)
    prepared_meta = {
        "frame_ids": np.asarray(anchor_frame_ids, dtype=np.int64).tolist(),
        "tail_frame_ids": np.asarray(tail_frame_ids, dtype=np.int64).tolist(),
        "anchor_frame_ids": np.asarray(anchor_frame_ids, dtype=np.int64).tolist(),
        "prev_frame_ids": np.asarray(prev_frame_ids, dtype=np.int64).tolist(),
        "ori_fps": float(ori_fps),
        "fps": float(target_fps if target_fps else ori_fps),
        "raw_shape": raw_shape,
        "resized_shape": list(resized.shape),
        "frame_pairs_shape": list(frame_pairs.shape),
        "view_layout": str(task.get("view_layout", "per_view")),
        "pair_frame_delta": int(effective_pair_frame_delta),
        "pair_mode": pair_mode,
        "encode_mode": str(encode_mode),
    }
    with open(paths["prepared_meta"], "w", encoding="utf-8") as f:
        json.dump(prepared_meta, f, ensure_ascii=False, indent=2)

    return {
        **task,
        "prepared_frames_path": paths["prepared_frames"],
        "frame_ids": np.asarray(anchor_frame_ids, dtype=np.int64),
        "tail_frame_ids": np.asarray(tail_frame_ids, dtype=np.int64),
        "prev_frame_ids": np.asarray(prev_frame_ids, dtype=np.int64),
        "pair_frame_delta": int(effective_pair_frame_delta),
        "pair_mode": pair_mode,
        "encode_mode": str(encode_mode),
        "ori_fps": float(ori_fps),
        "fps": float(target_fps if target_fps else ori_fps),
        "raw_shape": raw_shape,
        "resized_shape": tuple(resized.shape),
        "frame_pairs_shape": tuple(frame_pairs.shape),
    }


def iter_prepared_tasks(tasks: list[dict], args, resize_hw: tuple[int, int]):
    if args.num_workers <= 1:
        for task in tasks:
            try:
                yield prepare_vjepa_task(
                    task,
                    args.video_backend,
                    args.target_fps,
                    resize_hw,
                    args.encode_mode,
                    args.pair_frame_delta,
                )
            except Exception as exc:
                yield exc
        return

    max_in_flight = max(1, int(args.num_workers) * max(1, int(args.prefetch_factor)))
    task_iter = iter(tasks)
    pending = set()
    mp_context = get_context(args.worker_start_method)
    with ProcessPoolExecutor(max_workers=int(args.num_workers), mp_context=mp_context) as executor:
        while True:
            while len(pending) < max_in_flight:
                try:
                    task = next(task_iter)
                except StopIteration:
                    break
                pending.add(
                    executor.submit(
                        prepare_vjepa_task,
                        task,
                        args.video_backend,
                        args.target_fps,
                        resize_hw,
                        args.encode_mode,
                        args.pair_frame_delta,
                    )
                )
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    yield fut.result()
                except Exception as exc:
                    yield exc


# ---------------------------------------------------------------------------
# Phase 2: multi-GPU V-JEPA encoding
# ---------------------------------------------------------------------------

def _gpu_encode_worker(
    rank: int,
    world_size: int,
    devices: list[torch.device],
    dtype: torch.dtype,
    model_name: str,
    max_encode_frames: int,
    target_fps: Optional[float],
    all_prepared: list[dict],
    prepare_args=None,
) -> None:
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = devices[rank]
    my_tasks = all_prepared[rank::world_size]

    if not my_tasks:
        return

    model, _predictor = load_vjepa_model(model_name)
    model = model.to(device=device, dtype=torch.float32).eval()

    task_count = len(my_tasks)
    if prepare_args is not None:
        resumed = [task for task in my_tasks if "prepared_frames_path" in task]
        pending = [task for task in my_tasks if "prepared_frames_path" not in task]
        my_tasks = itertools.chain(resumed, iter_prepared_tasks(pending, prepare_args, (0, 0)))

    desc = f"[GPU {rank}]" if world_size > 1 else "videos"
    for prepared in make_progress(my_tasks, total=task_count, desc=desc, position=rank):
        if isinstance(prepared, Exception):
            raise prepared
        frame_pairs = np.load(prepared["prepared_frames_path"], mmap_mode="r")
        try:
            seq = encode_vjepa(model, frame_pairs, device, dtype, max_encode_frames)
        except Exception:
            # Clean up temp file even on failure
            cleanup_prepared_tmp(prepared["paths"])
            raise

        if seq.shape[0] != prepared["frame_pairs_shape"][0]:
            raise ValueError(
                f"Unexpected VJEPA time dimension: got {seq.shape[0]}, "
                f"expected {prepared['frame_pairs_shape'][0]}"
            )

        paths = prepared["paths"]
        os.makedirs(paths["chunk_dir"], exist_ok=True)
        meta = {
            "input_hw": (prepared["resized_shape"][1], prepared["resized_shape"][2]),
            "patch_size": 16,
            "tubelet_size": 2,
            "temporal_compression": 2,
            "pair_mode": str(prepared.get("pair_mode", "fixed_delta")),
            "pair_frame_delta": int(prepared.get("pair_frame_delta", 1)),
            "encode_mode": str(prepared.get("encode_mode", "pair")),
            "view_layout": str(prepared.get("view_layout", "per_view")),
            "prev_frame_ids": np.asarray(prepared["prev_frame_ids"], dtype=np.int64).tolist(),
            "tail_frame_ids": np.asarray(prepared["tail_frame_ids"], dtype=np.int64).tolist(),
            "model_name": model_name,
            "fps": float(prepared["fps"]),
            "ori_fps": float(prepared["ori_fps"]),
            "frame_source": prepared.get("frame_source", "video"),
            "dtype": str(dtype),
            "max_encode_frames": int(max_encode_frames),
        }
        np.save(paths["latent"], seq.to(torch.float16).numpy(), allow_pickle=False)
        np.save(paths["frame_ids"], np.asarray(prepared["frame_ids"], dtype=np.int64), allow_pickle=False)
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        cleanup_prepared_tmp(prepared["paths"])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    args = normalize_view_args(args)
    devices = parse_devices(args.device)
    dtype = to_torch_dtype(args.dtype)

    input_root = str(Path(args.dataset_dir).expanduser().resolve())
    dataset_dirs = discover_lerobot_dataset_dirs(input_root)
    dataset_dirs = filter_dataset_dirs_by_variant(dataset_dirs, args.dataset_variant)
    if not dataset_dirs:
        raise ValueError(f"No LeRobot dataset found under {input_root}. Expected meta/info.json")

    global_resize_hw = parse_resize_hw(args.resize_hw, default_hw=(0, 0)) if args.resize_hw is not None else None
    if global_resize_hw is not None:
        final_h, final_w = global_resize_hw
        if final_h % 16 != 0 or final_w % 16 != 0:
            raise ValueError("resize_hw must be divisible by patch size 16")

    tasks = []
    resumed_prepared_tasks: list[dict] = []
    dataset_summaries = []
    for dataset_dir in dataset_dirs:
        frames_root = resolve_dataset_output_root(
            dataset_dir, input_root, args.lmdb_root, len(dataset_dirs), default_leaf="lmdb"
        )
        output_root = resolve_dataset_output_root(
            dataset_dir, input_root, args.output_root, len(dataset_dirs), default_leaf="latents/VJEPA"
        )
        os.makedirs(output_root, exist_ok=True)

        info = load_json(os.path.join(dataset_dir, "meta", "info.json"))
        total_episodes = resolve_total_episodes(dataset_dir, info)
        chunks_size = int(info["chunks_size"])
        info_fps = float(info["fps"])
        video_keys = [k for k, v in info["features"].items() if isinstance(v, dict) and v.get("dtype") == "video"]

        episode_indices = list(range(total_episodes))
        if args.test and args.test_episode_index is not None:
            episode_indices = [args.test_episode_index]

        if args.view_preset == ROBOTWIN_VIEW_PRESET:
            missing = [key for key in ROBOTWIN_CAMERA_KEYS if key not in video_keys]
            if missing:
                raise ValueError(
                    f"robotwin preset requires source video keys {ROBOTWIN_CAMERA_KEYS}, missing {missing} in {dataset_dir}"
                )

        dataset_task_count = 0
        dataset_tmp_resume_count = 0
        dataset_video_missing_count = 0
        dataset_lmdb_missing_count = 0
        for episode_index in episode_indices:
            for video_key in video_keys:
                if args.test and args.test_video_key is not None and video_key != args.test_video_key:
                    continue
                video_path = build_video_path(dataset_dir, episode_index, chunks_size, video_key)
                frames_paths = build_frames_paths(frames_root, episode_index, chunks_size, video_key)
                video_exists = os.path.exists(video_path)
                lmdb_exists = os.path.isdir(frames_paths["frames_lmdb"])
                resize_hw = global_resize_hw or resolve_resize_hw_for_video_key(
                    args.model_name, video_key, args.view_preset
                )
                if resize_hw[0] % 16 != 0 or resize_hw[1] % 16 != 0:
                    raise ValueError(
                        f"resize_hw for video_key={video_key!r} must be divisible by patch size 16, got {resize_hw}"
                    )
                paths = build_teacher_paths(output_root, episode_index, chunks_size, video_key)
                if teacher_cache_exists(paths) and not args.overwrite:
                    with open(paths["meta"], "r", encoding="utf-8") as existing_file:
                        existing_meta = json.load(existing_file)
                    expected_mode = {"pair": "fixed_delta", "selfpair": "prev_or_self", "single_frame": "single_frame"}[args.encode_mode]
                    if existing_meta.get("pair_mode") != expected_mode:
                        raise ValueError(
                            f"Existing cache mode mismatch at {paths['meta']}: "
                            f"found {existing_meta.get('pair_mode')!r}, expected {expected_mode!r}. "
                            "Archive the old cache or choose a separate output directory; "
                            "refusing to silently reuse incompatible teacher features."
                        )
                    if prepared_tmp_exists(paths):
                        cleanup_prepared_tmp(paths)
                    continue
                frame_source = None
                if args.frame_source == "video":
                    if not video_exists:
                        dataset_video_missing_count += 1
                        continue
                    frame_source = "video"
                elif args.frame_source == "lmdb":
                    if not lmdb_exists:
                        dataset_lmdb_missing_count += 1
                        continue
                    frame_source = "lmdb"
                else:
                    if lmdb_exists:
                        frame_source = "lmdb"
                    elif video_exists:
                        frame_source = "video"
                    else:
                        dataset_video_missing_count += 1
                        dataset_lmdb_missing_count += 1
                        continue
                base_task = {
                    "dataset_dir": dataset_dir,
                    "video_key": video_key,
                    "episode_index": episode_index,
                    "chunks_size": chunks_size,
                    "paths": paths,
                    "info_fps": info_fps,
                    "view_layout": "per_view",
                    "resize_hw": resize_hw,
                    "frame_source": frame_source,
                }
                if frame_source == "video":
                    base_task["video_path"] = video_path
                else:
                    base_task["frames_lmdb_path"] = frames_paths["frames_lmdb"]
                if prepared_tmp_exists(paths) and not args.overwrite:
                    try:
                        resumed_prepared_tasks.append(
                            build_prepared_from_tmp(base_task, target_fps=args.target_fps)
                        )
                        dataset_tmp_resume_count += 1
                    except Exception as exc:
                        if args.skip_bad_videos:
                            print(f"[WARN] failed to recover prepared tmp {paths['prepared_frames']}: {exc}")
                            cleanup_prepared_tmp(paths)
                            continue
                        raise
                    continue
                tasks.append(base_task)
                dataset_task_count += 1
        dataset_summaries.append(
            (
                dataset_dir,
                output_root,
                frames_root,
                dataset_task_count,
                dataset_tmp_resume_count,
                dataset_video_missing_count,
                dataset_lmdb_missing_count,
                video_keys,
            )
        )

    print(f"datasets: {len(dataset_dirs)}")
    for (
        dataset_dir,
        output_root,
        frames_root,
        num_tasks,
        tmp_resume_count,
        video_missing_count,
        lmdb_missing_count,
        video_keys,
    ) in dataset_summaries:
        print(f"  dataset: {dataset_dir}")
        print(f"    vjepa_root: {output_root}")
        print(f"    lmdb_root : {frames_root}")
        print(f"    video_keys : {video_keys}")
        print(f"    prep_tasks : {num_tasks}")
        print(f"    tmp_resumed: {tmp_resume_count}")
        if video_missing_count:
            print(f"    skip_no_video: {video_missing_count}")
        if lmdb_missing_count:
            print(f"    skip_no_lmdb : {lmdb_missing_count}")
    print(f"total video tasks: {len(tasks)}")
    print(f"total tmp resumed: {len(resumed_prepared_tasks)}")
    resize_desc = (
        f"override={global_resize_hw[0]},{global_resize_hw[1]}"
        if global_resize_hw is not None
        else "preset-driven"
    )
    print(
        f"view_layout: {args.view_layout}, view_preset: {args.view_preset}, CPU workers: {args.num_workers}, "
        f"GPU devices: {[str(d) for d in devices]}, dtype: {args.dtype}, frame_source: {args.frame_source}, "
        f"resize_hw: {resize_desc}, encode_mode: {args.encode_mode}, pair_frame_delta: {args.pair_frame_delta}"
    )

    if not tasks and not resumed_prepared_tasks:
        print("All tasks already cached, nothing to do.")
        return

    if args.streaming and not args.test:
        # Each GPU owns disjoint episode/views. Only workers * prefetch_factor
        # temporary frame arrays per GPU are in flight, removed after encoding.
        pending = resumed_prepared_tasks + tasks
        if args.limit_tasks is not None:
            if args.limit_tasks <= 0:
                raise ValueError("limit_tasks must be positive")
            pending = pending[:args.limit_tasks]
        worker_args = (len(devices), devices, dtype, args.model_name,
                       args.max_encode_frames, args.target_fps, pending, args)
        if len(devices) == 1:
            _gpu_encode_worker(0, *worker_args)
        else:
            mp.spawn(_gpu_encode_worker, args=worker_args, nprocs=len(devices), join=True)
        return

    # Phase 1: parallel CPU video preparation
    print("\n[Phase 1] Preparing frame sources (decode/load + sample + resize + build V-JEPA clips)...")
    resize_hw = global_resize_hw or (0, 0)
    prepared_tasks: list[dict] = list(resumed_prepared_tasks)
    if tasks:
        with make_progress(total=len(tasks), desc="prep") as pbar:
            for result in iter_prepared_tasks(tasks, args, resize_hw):
                if isinstance(result, Exception):
                    if args.skip_bad_videos:
                        print(f"[WARN] failed to prepare video: {result}")
                        pbar.update(1)
                        continue
                    raise result
                prepared_tasks.append(result)
                pbar.update(1)
    else:
        print("No new decode/resize tasks; encoding resumed from existing tmp files only.")

    if not prepared_tasks:
        print("No videos successfully prepared.")
        return

    # Test mode: print info about first prepared task and exit
    if args.test:
        prepared = prepared_tasks[0]
        source_ref = prepared.get("video_path", prepared.get("frames_lmdb_path"))
        print(f"frame_source        : {prepared.get('frame_source', 'video')}")
        print(f"source_path         : {source_ref}")
        print(f"video_key           : {prepared['video_key']}")
        print(f"sampled_frames      : {prepared['raw_shape']}")
        print(f"resized_frames      : {prepared['resized_shape']}")
        print(f"frame_pairs_shape   : {prepared['frame_pairs_shape']}")
        return

    # Phase 2: multi-GPU V-JEPA encoding
    print(f"\n[Phase 2] Encoding with V-JEPA on {len(devices)} GPU(s)...")
    if len(devices) == 1:
        _gpu_encode_worker(
            rank=0,
            world_size=1,
            devices=devices,
            dtype=dtype,
            model_name=args.model_name,
            max_encode_frames=args.max_encode_frames,
            target_fps=args.target_fps,
            all_prepared=prepared_tasks,
        )
    else:
        mp.spawn(
            _gpu_encode_worker,
            args=(
                len(devices),
                devices,
                dtype,
                args.model_name,
                args.max_encode_frames,
                args.target_fps,
                prepared_tasks,
            ),
            nprocs=len(devices),
            join=True,
        )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
