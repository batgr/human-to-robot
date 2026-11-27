"""Turn a folder of raw videos into frame shards"""

import hashlib
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi
from scipy.spatial.transform import Rotation

from h2r.data.artifacts import active_root, dataset_lock, new_version, provenance, shards, write_manifest

VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
JPEG_END = b"\xff\xd9"


def split_of(video, split):
    """Deterministic split from a hash of the video id: adding videos never moves the others"""
    key = f"{split['seed']}:{video}".encode()
    u = int(hashlib.md5(key).hexdigest(), 16) / 16**32  # uniform in [0, 1)
    if u < split["test"]:
        return "test"
    if u < split["test"] + split["val"]:
        return "val"
    return "train"


def states_to_actions(states):
    """states (T, 7) -> actions (T - 1, 7): position delta, relative rotation as Euler angles, gripper delta"""
    rot = Rotation.from_euler("xyz", states[:, 3:6])
    turn = (rot[1:] * rot[:-1].inv()).as_euler(
        "xyz"
    )  # R_t+1 R_t^T, always in [-pi, pi]
    return np.concatenate(
        [np.diff(states[:, :3], axis=0), turn, np.diff(states[:, 6:], axis=0)], axis=1
    )


def frame_states(state_path, n_frames, fps):
    """The state at each of the n_frames kept frames (the nearest timestamp to frame k at k / fps): (n_frames, 7)"""
    table = pq.read_table(state_path)
    times = np.asarray(table["timestamp"].to_pylist())
    states = np.asarray(table["state"].to_pylist(), dtype=np.float64)
    idx = np.abs(times[None] - np.arange(n_frames)[:, None] / fps).argmin(1)
    return states[idx]


def extract_frames(path, fps, size, crop=True):
    """Resample to fps, resize the short side to size and center crop, or (crop False) resize the whole frame to
    size x size: list of JPEG bytes"""
    vf = (
        f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
        if crop
        else f"fps={fps},scale={size}:{size}"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        vf,
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "-",
    ]
    run = subprocess.run(cmd, capture_output=True)
    if run.returncode:
        return []  # unreadable video: dropped
    out = run.stdout
    frames = out.split(JPEG_END)[:-1]  # 0xFFD9 only appears as end of image
    return [f + JPEG_END for f in frames]


def write_video(frames, path, fps, crf):
    """RGB frames (H, W, 3) uint8 -> H.264 mp4 (yuv420p), one video frame per given frame"""
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), str(path)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)


def data_frame(frame, fps, crf, size):
    """One rendered frame through the chain of the data: H.264 video (crf), then extract_frames -> JPEG bytes.
    A raw render is about as far from the data as another episode's start (experimentation.ipynb, 9 Nov.)"""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "frame.mp4"
        write_video([frame], video, fps, crf)
        return extract_frames(video, fps, size)[0]


def split_key(video, by):
    path = Path(video)
    if by == "video":
        return video
    if by == "folder":
        return str(path.parent)
    if by == "scene":
        # <robot>/<task>/<policy>/episode_<seed>/<camera>; cameras, robots and policies share the scene.
        if len(path.parts) != 5 or not re.fullmatch(r"episode_\d+", path.parent.name):
            raise ValueError(f"expected a simulator episode path for split_by=scene: {video}")
        return f"{path.parts[1]}/{int(path.parent.name.removeprefix('episode_'))}"
    raise ValueError(f"unknown split_by: {by}")


def write_shards(cfg, rows, schema):
    out = Path(cfg["processed_dir"])
    buffers, counts, manifest = defaultdict(list), Counter(), []
    with dataset_lock(out), new_version(out) as stage:
        effective = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items() if k != "config_path"}
        (stage / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False))

        def flush(split):
            batch = buffers.pop(split)
            name = f"{split}-{counts[split]:05d}.parquet"
            counts[split] += 1
            pq.write_table(pa.Table.from_pylist(batch, schema=schema), stage / "frames" / name)
            for row in batch:
                manifest.append({"video": row["video"], "split": split, "n_frames": len(row["frames"]),
                                 "shard": name, "actions": row.get("actions") is not None})

        for row in rows:
            key = split_key(row["video"], cfg.get("split_by", "video"))
            split = split_of(key, cfg["split"])
            buffers[split].append(row)
            if len(buffers[split]) >= cfg["shard_size"]:
                flush(split)
        for split in list(buffers):
            flush(split)
        write_manifest(stage, manifest)
    for split in ("train", "val", "test"):
        kept = [m for m in manifest if m["split"] == split]
        print(f"{split}: {len(kept)} videos, {sum(m['n_frames'] for m in kept)} frames")
    return len(manifest)


def extract(cfg):
    raw = Path(cfg["raw_dir"])
    videos = sorted(str(p.relative_to(raw)) for p in raw.rglob("*")
                    if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    random.Random(cfg["split"]["seed"]).shuffle(videos)
    print(f"{len(videos)} videos in {raw}")

    columns = [("video", pa.string()), ("frames", pa.list_(pa.binary()))]
    if cfg.get("actions"):
        vector_list = pa.list_(pa.list_(pa.float32()))
        columns.extend([("actions", vector_list), ("states", vector_list)])

    def work(video):
        frames = extract_frames(raw / video, cfg["fps"], cfg["image_size"], cfg.get("crop", True))
        if len(frames) < cfg["min_frames"]:
            return None
        row = {"video": video, "frames": frames}
        state = (raw / video).parent / "state.parquet"
        if cfg.get("actions") and state.exists():
            states = frame_states(state, len(frames), cfg["fps"])
            row["actions"] = states_to_actions(states).astype(np.float32).tolist()
            row["states"] = states.astype(np.float32).tolist()
        return row

    def rows():
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            for start in range(0, len(videos), 256):
                yield from (r for r in pool.map(work, videos[start:start + 256]) if r is not None)
                print(f"{min(start + 256, len(videos))} / {len(videos)}", flush=True)

    kept = write_shards(cfg, rows(), pa.schema(columns))
    print(f"dropped (< {cfg['min_frames']} frames or unreadable): {len(videos) - kept}")


def resplit(cfg):
    """Repartition recorded episodes without decoding video or changing frames or actions."""
    if not cfg.get("source_dir"):
        raise ValueError("resplit requires source_dir, the existing dataset of simulator episodes")
    source = active_root(cfg["source_dir"])
    if Path(cfg["source_dir"]).resolve() == Path(cfg["processed_dir"]).resolve():
        raise ValueError("use a distinct processed_dir to keep the reference split")
    files = shards(source)
    if not files:
        raise ValueError(f"no frame shards in {source}")
    recipe = yaml.safe_load((source / "config.yaml").read_text())
    for key in ("split_by", "split", "shard_size", "processed_dir", "hf_repo", "private", "source_dir"):
        recipe[key] = cfg[key]
    recipe["source_dataset"] = provenance(source)

    def rows():
        for shard in files:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
                yield from batch.to_pylist()

    schema = pa.unify_schemas([pq.read_schema(path) for path in files])
    write_shards(recipe, rows(), schema)


def push(cfg):
    """Upload the active dataset, optionally under a subset folder in a shared Hub repository."""
    api = HfApi()
    root = Path(cfg["processed_dir"])
    # upload_folder walks real directories. Export public files as links to avoid copying raw videos.
    with dataset_lock(root), tempfile.TemporaryDirectory() as export:
        names = {p.name for p in shards(root)}
        if not names:
            raise ValueError(f"no frame shards to publish in {root}")
        skip = shutil.ignore_patterns(".h2r", ".cache", ".DS_Store", "._*", "*.arrow")

        def ignore(folder, entries):
            if Path(folder) == root / "frames":
                return set(entries) - names
            return skip(folder, entries) | {name for name in entries if not (Path(folder) / name).exists()}

        shutil.copytree(root, export, dirs_exist_ok=True, ignore=ignore,
                        copy_function=lambda src, dst: os.symlink(Path(src).resolve(), dst))
        api.create_repo(cfg["hf_repo"], repo_type="dataset", private=cfg["private"], exist_ok=True)
        api.upload_folder(
            repo_id=cfg["hf_repo"], folder_path=export, repo_type="dataset", path_in_repo=cfg.get("subset"),
            delete_patterns=[f"frames/{split}-*.parquet" for split in ("train", "val", "test")],
        )
    visibility = "private" if cfg["private"] else "public"
    where = f"{cfg['hf_repo']}/{cfg['subset']}" if cfg.get("subset") else cfg["hf_repo"]
    print(f"pushed {cfg['processed_dir']} to {where} ({visibility})")
