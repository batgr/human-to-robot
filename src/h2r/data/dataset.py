import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from h2r.data.artifacts import atomic_file, sha256, shards
from h2r.data.hub import allocate, download, fetch, keep, select

__all__ = ["ClipDataset", "allocate", "arrow", "decode", "download", "fetch", "keep", "read_episodes", "select", "shards", "windows"]


def decode(jpegs):
    """JPEG bytes -> (T, 3, H, W) uint8 frames"""
    frames = np.stack([np.asarray(Image.open(io.BytesIO(j))) for j in jpegs])
    return torch.from_numpy(frames).permute(0, 3, 1, 2)


def read_episodes(shard):
    """Videos of a shard that have actions: [{"video", "frames": JPEG bytes, "actions": (T - 1, act_dim)}], and
    "states": (T, state_dim) the absolute state at each frame when the shard has it"""
    columns = [c for c in ["video", "frames", "actions", "states"] if c in pq.read_schema(shard).names]
    return [r for r in pq.read_table(shard, columns=columns).to_pylist() if r["actions"] is not None]


def windows(episodes, horizon):
    """Non-overlapping windows of horizon + 1 states of every episode, as many as fit. episodes: {"s": states of each
    episode, (T_e, ...), the others per frame (T_e, ...) e.g. "x" or per transition (T_e - 1, ...) e.g. "a", "mu"}:
    lists, the episodes may differ in length (DROID), or tensors (E, T, ...) -> per frame (W, horizon + 1, ...), per
    transition (W, horizon, ...).
    Ordered by start time then episode: neighbouring windows come from different episodes (ControlledRollout takes
    another episode's actions from the neighbour)"""
    out = {k: [] for k in episodes}
    for t in range(0, max(len(s) for s in episodes["s"]) - horizon, horizon):
        for e, s in enumerate(episodes["s"]):
            if t + horizon < len(s):
                for k, v in episodes.items():
                    out[k].append(v[e][t : t + horizon + (len(v[e]) == len(s))])
    return {k: torch.stack(v) for k, v in out.items()}


def arrow(shard):
    """Memory-mappable frames for this exact Parquet. Workers keep their generation when a shard is replaced."""
    path = Path(shard).with_suffix(f".{sha256(shard)}.arrow")
    if not path.exists():
        frames = pq.read_table(shard, columns=["frames"]).column("frames")
        table = pa.table({"frames": frames.cast(pa.list_(pa.large_binary()))})
        with atomic_file(path) as tmp:
            with pa.OSFile(str(tmp), "wb") as f, pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
    return path


class ClipDataset(Dataset):
    """Clips of clip_len consecutive frames of every video, one starting every stride frames (stride 1: every start,
    neighbours share clip_len - 1 frames). The frames are memory-mapped from the .arrow copy of each shard: the RAM
    does not grow with the dataset (the OS pages in what is read), and a DataLoader worker reopens the files instead
    of receiving a pickled copy"""

    def __init__(self, root, split, clip_len=5, stride=1):
        self.paths = [arrow(p) for p in shards(root, split)]
        if not self.paths:
            raise ValueError(f"no frame shards for {split} in {root}")
        self.clip_len, self.stride = clip_len, stride
        self.chunks = self.open()
        lengths = np.concatenate([c.value_lengths().to_numpy() for c in self.chunks])
        self.where = np.concatenate(  # video -> (chunk, row)
            [np.stack([np.full(len(c), k), np.arange(len(c))], 1) for k, c in enumerate(self.chunks)])
        self.ends = np.cumsum(np.where(lengths >= clip_len, (lengths - clip_len) // stride + 1, 0))

    def open(self):
        return [c for p in self.paths for c in pa.ipc.open_file(pa.memory_map(str(p))).read_all().column("frames").chunks]

    def __getstate__(self):
        return self.__dict__ | {"chunks": None}  # workers reopen the memory maps

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, i):
        """Returns (clip_len, 3, H, W) uint8"""
        if self.chunks is None:
            self.chunks = self.open()
        v = int(np.searchsorted(self.ends, i, side="right"))
        s = (i - (int(self.ends[v - 1]) if v else 0)) * self.stride
        k, r = self.where[v]
        return decode(j.as_py() for j in self.chunks[k][int(r)].values[s : s + self.clip_len])
