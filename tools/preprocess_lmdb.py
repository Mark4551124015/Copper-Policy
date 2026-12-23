import os
import cv2
import json
import argparse
import shutil
import subprocess
import io
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Optional, Tuple

import lmdb
import numpy as np
from tqdm import tqdm
from PIL import Image

ROBOTWIN_CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
DEFAULT_ROBOTWIN_OUTPUT_KEY = ROBOTWIN_CAMERA_KEYS[0]
LEGACY_VIEW_PRESET = "legacy"
LIBERO_VIEW_PRESET = "libero"
ROBOTWIN_VIEW_PRESET = "robotwin"
ROBOTWIN_PER_VIEW_RESIZE = {
    "observation.images.cam_high": (288, 384),
    "observation.images.cam_left_wrist": (144, 192),
    "observation.images.cam_right_wrist": (144, 192),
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
        description="Precompute JPEG-frame LMDB caches from LeRobot videos with the same frame prep as preprocess_dino.py."
    )
    p.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="A LeRobot dataset root, or a parent directory containing multiple LeRobot-format subsets.",
    )
    p.add_argument(
        "--frames_output_root",
        type=str,
        default=None,
        help=(
            "Optional root for decoded JPEG-frame LMDBs. Default writes into each subset under lmdb/. "
            "Multi-subset mode mirrors subset-relative paths under this parent."
        ),
    )
    p.add_argument("--target_fps", type=float, default=None)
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
        choices=[LEGACY_VIEW_PRESET, LIBERO_VIEW_PRESET, ROBOTWIN_VIEW_PRESET],
        help=(
            "Per-view resize preset. "
            "'legacy' keeps the old per_view default, "
            "'libero' uses 224x224 for every view, "
            "'robotwin' uses cam_high=288x384 and wrist cams=144x192."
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
        "--num_workers",
        type=int,
        default=1,
        help="Parallel CPU workers for video decode, sampling, and resize.",
    )
    p.add_argument(
        "--prefetch_factor",
        type=int,
        default=2,
        help="Maximum in-flight decode jobs is num_workers * prefetch_factor.",
    )
    p.add_argument(
        "--worker_start_method",
        type=str,
        default="spawn",
        choices=["spawn", "fork", "forkserver"],
        help="Multiprocessing start method for CPU workers.",
    )
    p.add_argument("--video_backend", type=str, default="auto", choices=["auto", "cv2", "ffmpeg"])
    p.add_argument(
        "--frame_jpeg_quality",
        type=int,
        default=95,
        help="JPEG quality for LMDB frame storage. Matches preprocess_dino.py.",
    )
    p.add_argument(
        "--frame_jpeg_subsampling",
        type=int,
        default=0,
        help="JPEG chroma subsampling for LMDB frame storage. Matches preprocess_dino.py.",
    )
    p.add_argument("--overwrite", action="store_true")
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
        import av
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            return stream.width, stream.height, float(stream.average_rate or stream.base_rate or 0)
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
    return width, height, fps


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
    width, height, fps = ffprobe_video(video_path)
    executable = shutil.which("ffmpeg")
    if executable is None:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [executable, "-v", "error", "-nostdin", "-threads", "1", "-i", video_path,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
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


def parse_resize_hw(value: Optional[str], default_hw=(112, 112)) -> Tuple[int, int]:
    if value is None:
        return default_hw
    h, w = value.split(",")
    return int(h), int(w)


def default_resize_hw_for_layout(view_layout: str) -> Tuple[int, int]:
    return (112, 112)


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


def resolve_resize_hw_for_video_key(video_key: str, view_preset: str) -> Tuple[int, int]:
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
    return default_resize_hw_for_layout("per_view")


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


def frame_cache_exists(paths: dict[str, str]) -> bool:
    return os.path.isdir(paths["frames_lmdb"])


def jpeg_frame_key(index: int) -> bytes:
    return f"frame/{index:08d}".encode("ascii")


def encode_jpeg_rgb(frame: np.ndarray, quality: int, subsampling: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame).save(
        buf,
        format="JPEG",
        quality=int(quality),
        subsampling=int(subsampling),
    )
    return buf.getvalue()


def decode_jpeg_rgb(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def write_lmdb_jpeg_frames(frames: np.ndarray, out_path: str, quality: int, subsampling: int):
    tmp_path = out_path + ".tmp"
    if os.path.isdir(tmp_path):
        shutil.rmtree(tmp_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    raw_bytes = int(frames.shape[0]) * int(frames.shape[1]) * int(frames.shape[2]) * int(frames.shape[3])
    map_size = max(raw_bytes * 2 + 64 * 1024 * 1024, 256 * 1024 * 1024)
    env = lmdb.open(tmp_path, map_size=map_size, subdir=True, meminit=False)
    try:
        with env.begin(write=True) as txn:
            meta = {
                "format": "jpeg",
                "quality": int(quality),
                "subsampling": int(subsampling),
                "shape": list(frames.shape),
                "dtype": str(frames.dtype),
            }
            txn.put(b"__meta__", json.dumps(meta).encode("utf-8"))
            for idx, frame in enumerate(frames):
                txn.put(jpeg_frame_key(idx), encode_jpeg_rgb(frame, quality, subsampling))
        env.sync()
    finally:
        env.close()

    if os.path.isdir(out_path):
        shutil.rmtree(out_path)
    os.rename(tmp_path, out_path)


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


def build_tasks(
    args,
    dataset_dir: str,
    frames_root: str,
    total_episodes: int,
    chunks_size: int,
    video_keys: list[str],
    info_fps: float,
):
    tasks = []
    episode_indices = list(range(total_episodes))
    if args.test and args.test_episode_index is not None:
        episode_indices = [args.test_episode_index]

    if args.view_preset == ROBOTWIN_VIEW_PRESET:
        missing = [key for key in ROBOTWIN_CAMERA_KEYS if key not in video_keys]
        if missing:
            raise ValueError(
                f"robotwin preset requires source video keys {ROBOTWIN_CAMERA_KEYS}, missing {missing} in {dataset_dir}"
            )

    for episode_index in episode_indices:
        for video_key in video_keys:
            if args.test and args.test_video_key is not None and video_key != args.test_video_key:
                continue
            video_path = build_video_path(dataset_dir, episode_index, chunks_size, video_key)
            if not os.path.exists(video_path):
                continue
            resize_hw = args.global_resize_hw or resolve_resize_hw_for_video_key(video_key, args.view_preset)
            paths = build_frames_paths(frames_root, episode_index, chunks_size, video_key)
            if frame_cache_exists(paths) and not args.overwrite:
                continue
            tasks.append(
                {
                    "episode_index": episode_index,
                    "video_key": video_key,
                    "video_path": video_path,
                    "paths": paths,
                    "dataset_dir": dataset_dir,
                    "frames_root": frames_root,
                    "info_fps": float(info_fps),
                    "frame_jpeg_quality": int(args.frame_jpeg_quality),
                    "frame_jpeg_subsampling": int(args.frame_jpeg_subsampling),
                    "view_layout": "per_view",
                    "resize_hw": resize_hw,
                }
            )
    return tasks


def prepare_video_task(task: dict, video_backend: str, target_fps: Optional[float], resize_hw: tuple[int, int]):
    del resize_hw
    del task["resize_hw"]
    video_path = task["video_path"]
    frames_rgb, cap_fps = read_video_rgb(video_path, backend=video_backend)
    ori_fps = cap_fps if cap_fps > 0 else float(task["info_fps"])
    frame_ids = sample_frame_ids(len(frames_rgb), ori_fps, target_fps)
    sampled = frames_rgb[frame_ids]
    resized = sampled
    raw_shape = tuple(sampled.shape)

    paths = task["paths"]
    os.makedirs(paths["frames_chunk_dir"], exist_ok=True)
    write_lmdb_jpeg_frames(
        resized,
        paths["frames_lmdb"],
        quality=int(task["frame_jpeg_quality"]),
        subsampling=int(task["frame_jpeg_subsampling"]),
    )
    return {
        **task,
        "frame_ids": frame_ids,
        "ori_fps": float(ori_fps),
        "fps": float(target_fps if target_fps else ori_fps),
        "raw_shape": raw_shape,
        "resized_shape": tuple(resized.shape),
    }


def iter_prepared_tasks(tasks: list[dict], args, resize_hw: tuple[int, int]):
    if args.num_workers <= 1:
        for task in tasks:
            try:
                yield prepare_video_task(task, args.video_backend, args.target_fps, resize_hw)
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
                        prepare_video_task,
                        task,
                        args.video_backend,
                        args.target_fps,
                        resize_hw,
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


def main():
    args = parse_args()
    args = normalize_view_args(args)
    input_root = str(Path(args.dataset_dir).expanduser().resolve())
    dataset_dirs = discover_lerobot_dataset_dirs(input_root)
    dataset_dirs = filter_dataset_dirs_by_variant(dataset_dirs, args.dataset_variant)
    if not dataset_dirs:
        raise ValueError(f"No LeRobot dataset found under {input_root}. Expected meta/info.json")

    args.global_resize_hw = parse_resize_hw(args.resize_hw, default_hw=(0, 0)) if args.resize_hw is not None else None
    if args.global_resize_hw is not None:
        final_h, final_w = args.global_resize_hw
        if final_h <= 0 or final_w <= 0:
            raise ValueError(f"Invalid global resize_hw override: {args.global_resize_hw}")
    else:
        final_h, final_w = default_resize_hw_for_layout("per_view")

    tasks = []
    dataset_summaries = []
    for dataset_dir in dataset_dirs:
        frames_root = resolve_dataset_output_root(
            dataset_dir, input_root, args.frames_output_root, len(dataset_dirs), default_leaf="lmdb"
        )
        os.makedirs(frames_root, exist_ok=True)

        info = load_json(os.path.join(dataset_dir, "meta", "info.json"))
        total_episodes = resolve_total_episodes(dataset_dir, info)
        chunks_size = int(info["chunks_size"])
        info_fps = float(info["fps"])
        video_keys = [k for k, v in info["features"].items() if isinstance(v, dict) and v.get("dtype") == "video"]
        dataset_tasks = build_tasks(
            args,
            dataset_dir,
            frames_root,
            total_episodes,
            chunks_size,
            video_keys,
            info_fps,
        )
        tasks.extend(dataset_tasks)
        dataset_summaries.append((dataset_dir, frames_root, len(dataset_tasks), video_keys))

    print(f"datasets: {len(dataset_dirs)}")
    for dataset_dir, frames_root, num_tasks, video_keys in dataset_summaries:
        print(f"  dataset: {dataset_dir}")
        print(f"    lmdb_root  : {frames_root}")
        print(f"    video_keys : {video_keys}")
        print(f"    tasks      : {num_tasks}")
    print(f"total video tasks: {len(tasks)}")
    resize_desc = (
        f"override={final_h},{final_w}"
        if args.global_resize_hw is not None
        else "preset-driven"
    )
    print(
        f"view_layout: {args.view_layout}, "
        f"view_preset: {args.view_preset}, "
        f"decode workers: {args.num_workers}, "
        f"prefetch_factor: {args.prefetch_factor}, "
        f"start_method: {args.worker_start_method}, "
        f"frame_jpeg: Q{args.frame_jpeg_quality}/subsampling={args.frame_jpeg_subsampling}, "
        f"resize_hw: {resize_desc}"
    )

    if not tasks:
        print("All tasks already cached, skipping LMDB encoding.")
        return

    iterator = iter_prepared_tasks(tasks, args, (final_h, final_w))
    with make_progress(total=len(tasks), desc="videos") as pbar:
        for _task in range(len(tasks)):
            try:
                prepared = next(iterator)
                if isinstance(prepared, Exception):
                    raise prepared
            except Exception as e:
                if args.skip_bad_videos:
                    print(f"[WARN] failed to prepare video: {e}")
                    pbar.update(1)
                    continue
                raise

            if args.test:
                restored = load_lmdb_jpeg_frames(prepared["paths"]["frames_lmdb"])
                video_ref = prepared.get("video_path", prepared.get("video_paths"))
                print(f"video_path          : {video_ref}")
                print(f"video_key           : {prepared['video_key']}")
                print(f"sampled_frames      : {prepared['raw_shape']}")
                print(f"resized_frames      : {prepared['resized_shape']}")
                print(f"lmdb_path           : {prepared['paths']['frames_lmdb']}")
                print(f"roundtrip_frames    : {tuple(restored.shape)}")
                print(f"fps                 : {prepared['fps']}")
                print(f"ori_fps             : {prepared['ori_fps']}")
                return

            pbar.update(1)


if __name__ == "__main__":
    main()
