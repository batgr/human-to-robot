import io
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from h2r.data.prepare import extract, extract_frames, frame_states, states_to_actions


def vjepa2_actions(poses):
    """poses_to_diffs of V-JEPA 2-AC (app/vjepa_droid/droid.py), the reference definition"""
    matrices = [Rotation.from_euler("xyz", t).as_matrix() for t in poses[:, 3:6]]
    turn = [Rotation.from_matrix(matrices[t + 1] @ matrices[t].T).as_euler("xyz") for t in range(len(poses) - 1)]
    return np.concatenate([np.diff(poses[:, :3], axis=0), np.stack(turn), np.diff(poses[:, 6:], axis=0)], axis=1)


def test_actions_match_vjepa2():
    poses = np.random.default_rng(0).uniform(-3, 3, (20, 7))
    assert np.allclose(states_to_actions(poses), vjepa2_actions(poses), atol=1e-9)


def test_rotation_does_not_jump_at_pi():
    poses = np.zeros((2, 7))
    poses[:, 5] = [3.1, -3.1]  # yaw crosses pi: a small turn, not -6.2 rad
    assert abs(states_to_actions(poses)[0, 5] - (2 * np.pi - 6.2)) < 1e-9


def test_states_sampled_at_kept_frames(tmp_path):
    times = np.arange(30) / 15  # 15 fps
    states = np.zeros((30, 7))
    states[:, 0] = times  # x grows by 1 m/s
    pq.write_table(pa.table({"timestamp": times, "state": states.tolist()}), tmp_path / "state.parquet")
    kept = frame_states(tmp_path / "state.parquet", 5, fps=4)  # frames at 0, 0.25, ... 1 s
    nearest = np.array([0, 4, 7, 11, 15]) / 15  # nearest 15 fps timestamps (0.5 s: tie, the earlier one)
    assert np.allclose(kept[:, 0], nearest, atol=1e-6)


def test_frames_resized_without_crop(tmp_path):
    video(tmp_path / "wide.mp4")
    frames = extract_frames(tmp_path / "wide.mp4", 4, 64, crop=False)
    assert frames and Image.open(io.BytesIO(frames[0])).size == (64, 64)


def video(path, seconds=2, fps=15):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x240:rate={fps}",
           "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


@pytest.mark.parametrize("with_actions", [True, False])
def test_extract(tmp_path, with_actions):
    raw, out = tmp_path / "raw", tmp_path / "out"
    video(raw / "human/clip.mp4")
    for cam in ("exterior_1_left", "exterior_2_left"):
        video(raw / f"robot/episode_000001/{cam}.mp4")
    times = np.arange(30) / 15
    states = np.random.default_rng(0).normal(size=(30, 7))
    pq.write_table(pa.table({"timestamp": times, "state": states.tolist()}), raw / "robot/episode_000001/state.parquet")
    config = tmp_path / "config.yaml"
    config.write_text("")
    cfg = {"raw_dir": raw, "processed_dir": out, "fps": 4, "image_size": 64, "min_frames": 5, "shard_size": 10,
           "split": {"val": 0.0, "test": 0.0, "seed": 0}, "actions": with_actions, "split_by": "folder",
           "config_path": config}
    extract(cfg)
    rows = {r["video"]: r for p in (out / "frames").glob("*.parquet") for r in pq.read_table(p).to_pylist()}
    assert len(rows) == 3
    if not with_actions:
        assert all("actions" not in r for r in rows.values())  # same shards as before the option
        return
    assert rows["human/clip.mp4"]["actions"] is None
    cams = [rows[f"robot/episode_000001/{c}.mp4"] for c in ("exterior_1_left", "exterior_2_left")]
    assert len(cams[0]["actions"]) == len(cams[0]["frames"]) - 1 == 7  # 2 s at 4 fps: 8 frames
    assert cams[0]["actions"] == cams[1]["actions"]
    assert len(cams[0]["states"]) == len(cams[0]["frames"])  # the absolute state at each frame
    expected = states_to_actions(np.asarray(cams[0]["states"], dtype=np.float64))
    assert np.allclose(cams[0]["actions"], expected, atol=1e-4)


def test_reextract_commits_a_complete_version(tmp_path, monkeypatch):
    from h2r.data.artifacts import active_root, shards

    out = tmp_path / "out"
    raw = out / "raw"
    raw.mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (raw / name).touch()
    config = tmp_path / "original.yaml"
    config.write_text("fps: 4")
    cfg = {"raw_dir": raw, "processed_dir": out, "fps": 8, "image_size": 8, "min_frames": 2,
           "shard_size": 1, "split": {"val": 0, "test": 0, "seed": 0}, "config_path": config}
    monkeypatch.setattr("h2r.data.prepare.extract_frames", lambda *args: [b"x", b"y"])
    extract(cfg)
    previous = active_root(out)
    (raw / "b.mp4").unlink()
    with monkeypatch.context() as patch:
        patch.setattr("h2r.data.prepare.extract_frames", lambda *args: [])
        with pytest.raises(ValueError, match="no videos"):
            extract(cfg)
    assert active_root(out) == previous and len(shards(out)) == 2

    extract(cfg)
    assert len(shards(previous)) == 2 and len(shards(out)) == 1
    assert [r["video"] for r in pq.read_table(out / "manifest.parquet").to_pylist()] == ["a.mp4"]
    assert len(list((out / "frames").glob("*.parquet"))) == 1
    assert yaml.safe_load((out / "config.yaml").read_text())["fps"] == 8
    assert (raw / "a.mp4").is_file()


def test_scene_key_groups_robots_policies_and_cameras():
    from h2r.data.prepare import split_key

    keys = {split_key(f"{robot}/Lift/{policy}/episode_000001/{cam}.mp4", "scene")
            for robot in ("Panda", "Sawyer") for policy in ("scripted", "random") for cam in ("left", "right")}
    assert keys == {"Lift/1"}
    assert split_key("Panda/PickPlaceCan/scripted/episode_000001/right.mp4", "scene") not in keys
    with pytest.raises(ValueError, match="simulator episode"):
        split_key("human.mp4", "scene")


def test_resplit_preserves_episodes(tmp_path):
    from h2r.data.artifacts import shards
    from h2r.data.prepare import resplit, write_shards

    source, out = tmp_path / "v3", tmp_path / "scene"
    rows = [{"video": f"Panda/Lift/{policy}/episode_{seed}/left.mp4", "frames": [b"a", b"b"],
             "actions": [[float(seed)]]} for seed in range(10) for policy in ("scripted", "random")]
    schema = pa.Table.from_pylist(rows).schema
    cfg = {"processed_dir": source, "split_by": "folder", "split": {"val": .2, "test": .2, "seed": 0},
           "shard_size": 2, "hf_repo": "me/sim", "private": True}
    write_shards(cfg, rows, schema)
    cfg |= {"source_dir": source, "processed_dir": out, "split_by": "scene"}
    resplit(cfg)
    records = [row for shard in shards(out) for row in pq.read_table(shard).to_pylist()]
    assert sorted(records, key=lambda r: r["video"]) == sorted(rows, key=lambda r: r["video"])
    scene_splits = {}
    for row in pq.read_table(out / "manifest.parquet").to_pylist():
        seed = Path(row["video"]).parent.name
        assert scene_splits.setdefault(seed, row["split"]) == row["split"]
    assert yaml.safe_load((out / "config.yaml").read_text())["source_dataset"]["id"]


def test_push_exports_only_the_active_version(tmp_path, monkeypatch):
    from h2r.data.prepare import push, write_shards

    out = tmp_path / "dataset"
    cfg = {"processed_dir": out, "split": {"val": 0, "test": 0, "seed": 0}, "shard_size": 1,
           "hf_repo": "me/sim", "private": True, "subset": "sim"}
    rows = [{"video": video, "frames": [b"x"]} for video in ("a", "b")]
    schema = pa.Table.from_pylist(rows).schema
    write_shards(cfg, rows, schema)
    write_shards(cfg, rows[:1], schema)
    raw = out / "raw/episode.mp4"
    raw.parent.mkdir()
    raw.write_bytes(b"raw video")
    (out / "frames/old.arrow").touch()
    api = Mock()
    monkeypatch.setattr("h2r.data.prepare.HfApi", lambda: api)

    def inspect_upload(folder_path, path_in_repo, delete_patterns, **kwargs):
        root = Path(folder_path)
        exported = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        assert exported == {"config.yaml", "manifest.parquet", "raw/episode.mp4", "frames/train-00000.parquet"}
        assert (root / "raw/episode.mp4").read_bytes() == raw.read_bytes()
        assert path_in_repo == "sim"
        assert set(delete_patterns) == {f"frames/{s}-*.parquet" for s in ("train", "val", "test")}

    api.upload_folder.side_effect = inspect_upload
    push(cfg)
    api.upload_folder.assert_called_once()
    with pytest.raises(ValueError, match="no frame shards"):
        push(cfg | {"processed_dir": tmp_path / "empty"})
    api.create_repo.assert_called_once()


def test_manifest_rejects_mismatched_frame_counts(tmp_path):
    from h2r.data.artifacts import write_manifest

    frames = tmp_path / "frames"
    frames.mkdir()
    shard = "train-00000.parquet"
    pq.write_table(pa.table({"video": ["a"], "frames": [[b"a", b"b"]]}), frames / shard)
    with pytest.raises(ValueError, match=shard):
        write_manifest(tmp_path, [{"video": "a", "n_frames": 1, "shard": shard, "split": "train"}])
