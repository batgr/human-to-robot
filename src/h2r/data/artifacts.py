"""The manifest identifies the frame shards in a dataset. Published versions are immutable."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from huggingface_hub.utils import WeakFileLock


def sha256(path):
    path = Path(path)
    stat = path.stat()
    return _file_hash(path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=4096)
def _file_hash(path, *_file_version):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def link_or_copy(source, dest):
    """Reuse immutable files without downloading or duplicating them on the same filesystem."""
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def active_root(root):
    """Pin the current generation once, keeping ordinary, older dataset directories readable."""
    current = Path(root) / ".h2r" / "current"
    return current.resolve(strict=True) if current.is_symlink() else Path(root)


def write_manifest(root, rows):
    if not rows:
        raise ValueError("no videos to publish")
    expected = defaultdict(Counter)
    for row in rows:
        expected[row["shard"]][row["video"], row["n_frames"]] += 1
    hashes = {}
    for name, videos in expected.items():
        path = root / "frames" / name
        actual = Counter()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["video", "frames"]):
            lengths = pc.list_value_length(batch["frames"]).to_pylist()
            actual.update(zip(batch["video"].to_pylist(), lengths))
        if actual != videos:
            raise ValueError(f"videos or frame counts differ from the manifest in {name}")
        hashes[name] = sha256(path)
    table = pa.Table.from_pylist([r | {"sha256": hashes[r["shard"]]} for r in rows])
    pq.write_table(table, root / "manifest.parquet")


def inventory(root):
    """Expected path -> (split, number of videos, digest). Old manifests have no digest."""
    root = active_root(root)
    manifest = root / "manifest.parquet"
    if not manifest.exists():
        markers = ("fetch.yaml", "download.yaml", "config.yaml", ".cache/huggingface/download")
        if any((root / name).exists() for name in markers):
            raise FileNotFoundError(f"missing dataset manifest: {manifest}")
        return {p: (p.name.split("-", 1)[0], None, None) for p in sorted((root / "frames").glob("*-*.parquet"))}

    columns = ["split", "shard"]
    if "sha256" in pq.read_schema(manifest).names:
        columns.append("sha256")
    rows = pq.read_table(manifest, columns=columns).to_pylist()
    counts = Counter((r["shard"], r["split"], r.get("sha256")) for r in rows)
    files = {}
    for (name, split, digest), count in counts.items():
        path = root / "frames" / name
        if Path(name).name != name or path in files:
            raise ValueError(f"invalid or conflicting shard in {manifest}: {name}")
        files[path] = (split, count, digest)
    return files


def damaged(files):
    problems = {}
    for path, (_, count, digest) in files.items():
        if not path.is_file():
            problems[path] = "missing"
        elif digest and sha256(path) != digest:
            problems[path] = "checksum mismatch"
        else:
            try:
                row_count = pq.read_metadata(path).num_rows
                if count is not None and row_count != count:
                    problems[path] = "wrong number of videos"
            except (OSError, pa.ArrowInvalid):
                problems[path] = "unreadable Parquet"
    return problems


def shards(root, split=None):
    root = active_root(root)
    for name in ("fetch.yaml", "download.yaml"):
        receipt = root / name
        if receipt.is_file():
            record = yaml.safe_load(receipt.read_text())
            expected = dict(record.get("extras", {}))
            if record.get("manifest_sha256"):
                expected["manifest.parquet"] = record["manifest_sha256"]
            for filename, digest in expected.items():
                path = root / filename
                if not path.is_file() or sha256(path) != digest:
                    raise ValueError(f"missing or changed dataset file: {path}")
    files = inventory(root)
    problems = damaged(files)
    if problems:
        details = ", ".join(f"{p.name} ({reason})" for p, reason in problems.items())
        raise ValueError(f"incomplete dataset {root}: {details}")
    return sorted(path for path, info in files.items() if split is None or info[0] == split)


def snapshot_revision(root, files):
    """Recover a legacy Hub commit only when the local files match their recorded ETags."""
    metadata = root / ".cache/huggingface/download"
    revisions = set()
    for name, digest in files.items():
        receipt = metadata / (name + ".metadata")
        if not receipt.is_file():
            return None
        lines = receipt.read_text().splitlines()
        if len(lines) < 2:
            return None
        revision, etag = lines[:2]
        if len(etag) == 40:  # regular Git blobs include the size header; LFS records SHA-256 directly.
            path = root / name
            blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, lambda: blob).hexdigest()
        if etag != digest or not re.fullmatch(r"[0-9a-f]{40}", revision):
            return None
        revisions.add(revision)
    return revisions.pop() if len(revisions) == 1 else None


def provenance(root):
    root = active_root(root)
    files = {f"frames/{p.name}": sha256(p) for p in shards(root)}
    if not files:
        raise ValueError(f"no frame shards in {root}")
    for name in ("manifest.parquet", "config.yaml", "fetch.yaml", "download.yaml"):
        if (root / name).is_file():
            files[name] = sha256(root / name)
    info = {"id": fingerprint(files)}
    for name in ("fetch.yaml", "download.yaml"):
        if (root / name).is_file():
            record = yaml.safe_load((root / name).read_text())
            info.update(repo=record["request"]["repo"], revision=record.get("revision"))
            return info
    config = root / "config.yaml"
    recipe = (yaml.safe_load(config.read_text()) or {}) if config.is_file() else {}
    if recipe.get("source_dataset"):
        info["source_dataset"] = recipe["source_dataset"]
    if recipe.get("hf_repo") and (revision := snapshot_revision(root, files)):
        info.update(repo=recipe["hf_repo"], revision=revision)
    return info


def dataset_lock(root):
    store = Path(root) / ".h2r"
    store.mkdir(parents=True, exist_ok=True)
    return WeakFileLock(store / "writer.lock")


@contextmanager
def new_version(root):
    """Under dataset_lock, build a complete version and switch readers with a single rename.

    Only generated entries get public links. In particular raw/ can live alongside frames/.
    """
    root = Path(root)
    store = root / ".h2r"
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        work = Path(tmp)
        stage = work / "dataset"
        (stage / "frames").mkdir(parents=True)
        yield stage
        if not shards(stage):
            raise ValueError(f"no shards to publish in {root}")
        current = store / "current"
        names = {p.name for p in stage.iterdir()}
        if not current.is_symlink():
            # During the first flat-layout migration readers can already pin the entire old version.
            managed = names | {"config.yaml", "fetch.yaml", "download.yaml"}
            previous = [root / name for name in managed if (root / name).exists()]
            if previous:
                legacy = store / f"legacy-{uuid4().hex}"
                legacy.mkdir()
                for path in previous:
                    if path.is_dir():
                        shutil.copytree(path, legacy / path.name, copy_function=link_or_copy)
                    else:
                        link_or_copy(path, legacy / path.name)
                current.symlink_to(legacy.name, target_is_directory=True)
                names.update(p.name for p in previous)

        for name in names:
            public = root / name
            target = Path(".h2r/current") / name
            if public.is_symlink() and public.readlink() == target:
                continue
            link = work / "link"
            link.symlink_to(target, target_is_directory=name == "frames")
            if public.is_dir() and not public.is_symlink():
                public.rename(work / f"old-{name}")
            link.replace(public)
        snapshot = store / uuid4().hex
        stage.rename(snapshot)
        pointer = work / "next"
        pointer.symlink_to(snapshot.name, target_is_directory=True)
        pointer.replace(current)


@contextmanager
def atomic_file(path):
    """Concurrent cache writers use separate temporary files on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
