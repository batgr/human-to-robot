"""Download frame datasets and reproducible selections from the Hugging Face Hub."""

import hashlib
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import huggingface_hub as hub
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from h2r.data.artifacts import (
    active_root, damaged, dataset_lock, inventory, link_or_copy, new_version, sha256,
    shards, snapshot_revision, write_manifest,
)


def allocate(available, hours):
    """Hours taken from each subset: equal shares, a subset with less gives all it has and the others share the rest"""
    take, left = {}, hours
    for i, (s, a) in enumerate(sorted(available.items(), key=lambda x: x[1])):
        take[s] = min(a, left / (len(available) - i))
        left -= take[s]
    return take


def select(manifest, share, seed, subset=""):
    """Rows of a subset's manifest making up share (0-1) of the frames of each split: whole shards in a seeded order,
    the videos of the last in a seeded order (extract shuffles the videos, a shard is a random sample), the last video
    cut to its first frames (its row's n_frames lowered). The same seed with a larger share keeps the smaller
    selection"""
    rank = lambda key: hashlib.md5(f"{seed}:{subset}/{key}".encode()).hexdigest()
    out = []
    for split in sorted({r["split"] for r in manifest}):
        rows = sorted((r for r in manifest if r["split"] == split), key=lambda r: (rank(r["shard"]), rank(r["video"])))
        target, got = round(share * sum(r["n_frames"] for r in rows)), 0
        for r in rows:
            if got >= target:
                break
            out.append(r | {"n_frames": min(r["n_frames"], target - got)})
            got += out[-1]["n_frames"]
    return out


def keep(table, videos, cut):
    """Rows of table for the kept videos; the lists of a video kept in part (cut: video -> (n, T)) cut to its first n
    frames: per frame (T long) to n, per transition (T - 1) to n - 1"""
    table = table.filter(pc.is_in(table["video"], pa.array(videos)))
    if not cut.keys() & set(videos):
        return table
    trim = lambda r, n, t: {k: v[: n - (t - len(v))] if isinstance(v, list) else v for k, v in r.items()}
    rows = [trim(r, *cut[r["video"]]) if r["video"] in cut else r for r in table.to_pylist()]
    return pa.Table.from_pylist(rows, schema=table.schema)


def commit(repo, revision=None):
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    return hub.HfApi().dataset_info(repo, revision=revision).sha


def _available(root, receipt):
    """Which outputs are reusable, including trimmed shards. The receipt pins their source."""
    manifest = root / "manifest.parquet"
    if not manifest.is_file() or (receipt.get("manifest_sha256") and sha256(manifest) != receipt["manifest_sha256"]):
        return set(), False
    try:
        files = inventory(root)
    except (OSError, ValueError):
        return set(), False
    bad = damaged(files)
    good = {p.name for p in files if p not in bad}
    for name, digest in receipt.get("extras", {}).items():
        if (root / name).is_file() and sha256(root / name) == digest:
            good.add(name)
        else:
            bad[root / name] = "missing or changed"
    return good, bool(files) and not bad


def _receipt(root, name):
    path = root / name
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


def _requested_commit(repo, revision, saved):
    pinned = saved.get("revision")
    requested = commit(repo, revision) if revision else pinned
    if pinned and requested != pinned:
        raise ValueError(f"dataset holds revision {pinned}: take another root for {requested}")
    return requested


def fetch(repo, root, subsets=None, hours=None, seed=0, revision=None):
    """Fetch whole or trimmed shards at one Hub commit. Repeating a request repairs its missing files."""
    request = {"repo": repo, "subsets": subsets, "hours": hours, "seed": seed}
    with dataset_lock(root):
        _restore_selection(root, request, revision)


def _restore_selection(root, request, revision):
    """Called under the writer lock by either fetch or download."""
    current = active_root(root)
    saved = _receipt(current, "fetch.yaml")
    if saved and saved["request"] != request:
        raise ValueError(f"{root} holds another selection (fetch.yaml): take another root")
    pinned = saved.get("revision")
    requested = _requested_commit(request["repo"], revision, saved)
    reusable, complete = _available(current, saved) if pinned else (set(), False)
    if complete:
        return
    revision = requested or commit(request["repo"])
    with new_version(root) as stage, tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        _fetch_selection(request, revision, current, reusable, stage, Path(tmp))
        if saved and not pinned and (current / "manifest.parquet").is_file():
            columns = ["subset", "split", "shard", "video", "n_frames"]
            order = [(key, "ascending") for key in columns]
            old = pq.read_table(current / "manifest.parquet", columns=columns).sort_by(order)
            new = pq.read_table(stage / "manifest.parquet", columns=columns).sort_by(order)
            if not old.equals(new):
                raise ValueError("the legacy selection differs at this Hub commit: specify its original revision")


def _write_selection(src, dest, rows, total_videos, cuts):
    """Preserve a complete shard byte-for-byte, or trim it to the selected videos and frames."""
    expected = rows[0].get("sha256")
    if expected and sha256(src) != expected:
        raise ValueError(f"source checksum mismatch: {src}")
    videos = [r["video"] for r in rows]
    if len(rows) == total_videos and not cuts.keys() & set(videos):
        link_or_copy(src, dest)
    else:
        pq.write_table(keep(pq.read_table(src), videos, cuts), dest)


def _fetch_selection(request, revision, current, reusable, stage, tmp):
    repo, subsets = request["repo"], request["subsets"]
    source = {"repo_type": "dataset", "revision": revision}
    files = hub.HfApi().list_repo_files(repo, **source)
    every = sorted(f.split("/")[0] for f in files if f.count("/") == 1 and f.endswith("/manifest.parquet"))
    if subsets is None:
        names = every
    else:
        names = [subsets] if isinstance(subsets, str) else list(subsets)
    if not names or len(set(names)) != len(names) or set(names) - set(every):
        raise ValueError(f"unknown or empty selection {names} in {repo}, which has {every}")

    def get(name):
        return Path(hub.hf_hub_download(repo, name, local_dir=tmp, **source))

    settings, manifests = {}, {}
    for s in names:
        cfg = yaml.safe_load(get(f"{s}/config.yaml").read_text())
        settings[s] = {"fps": cfg["fps"], "image_size": cfg["image_size"], "crop": cfg.get("crop", True)}
        manifests[s] = pq.read_table(get(f"{s}/manifest.parquet")).to_pylist()
    frames = settings[names[0]]
    if any(value != frames for value in settings.values()):
        raise ValueError(f"subsets with different frames: {settings}")
    frames_per_hour = frames["fps"] * 3600
    available = {s: sum(r["n_frames"] for r in rows) / frames_per_hour for s, rows in manifests.items()}
    if any(value <= 0 for value in available.values()):
        raise ValueError(f"empty subset in {available}")
    take = available if request["hours"] is None else allocate(available, request["hours"])
    selected = {s: select(manifests[s], take[s] / available[s], request["seed"], s) for s in names}
    auxiliary = defaultdict(list)
    for filename in files:
        folder, _, name = filename.partition("/")
        if folder in selected and "/" not in name and name.endswith(".parquet") and name != "manifest.parquet":
            auxiliary[folder].append(name)

    def local_name(subset, shard):
        if Path(shard).name != shard:
            raise ValueError(f"invalid shard name: {shard}")
        return shard.replace("-", f"-{subset}-", 1)

    needed = {f"{s}/frames/{r['shard']}" for s, kept in selected.items() for r in kept
              if local_name(s, r["shard"]) not in reusable}
    needed.update(f"{s}/{name}" for s in names for name in auxiliary[s] if name not in reusable)
    if needed:
        hub.snapshot_download(repo, local_dir=tmp, allow_patterns=sorted(needed), **source)

    manifest, extras, hours = [], {}, {}
    for s in names:
        rows = manifests[s]
        shard_sizes = Counter(r["shard"] for r in rows)
        kept = selected[s]
        full = {r["video"]: r["n_frames"] for r in rows}
        cuts = {r["video"]: (r["n_frames"], full[r["video"]]) for r in kept if r["n_frames"] < full[r["video"]]}
        groups = defaultdict(list)
        for r in kept:
            groups[r["shard"]].append(r)
        for shard, group in groups.items():
            name = local_name(s, shard)
            dest = stage / "frames" / name
            if name in reusable:
                link_or_copy(current / "frames" / name, dest)
            else:
                _write_selection(tmp / s / "frames" / shard, dest, group, shard_sizes[shard], cuts)
            for r in group:
                manifest.append({"subset": s, "video": r["video"], "split": r["split"],
                                 "n_frames": r["n_frames"], "shard": name})
        for name in auxiliary[s]:
            tables = extras.setdefault(name, [])
            if name not in reusable:
                table = pq.read_table(tmp / s / name)
                if "video" in table.column_names:
                    table = keep(table, [r["video"] for r in kept], cuts)
                tables.append(table)
        hours[s] = {split: round(sum(r["n_frames"] for r in kept if r["split"] == split) / frames_per_hour, 3)
                    for split in ("train", "val", "test")}

    for name, tables in extras.items():
        if name in reusable:
            link_or_copy(current / name, stage / name)
        else:
            pq.write_table(pa.concat_tables(tables, promote_options="default"), stage / name)
    write_manifest(stage, manifest)
    receipt = {"request": request, "revision": revision, "frames": frames, "hours": hours,
               "manifest_sha256": sha256(stage / "manifest.parquet"),
               "extras": {name: sha256(stage / name) for name in extras}}
    (stage / "fetch.yaml").write_text(yaml.safe_dump(receipt))


def download(repo, root, revision=None):
    """Materialize a flat Hub dataset, or validate a dataset already prepared locally."""
    if repo is None:
        if not shards(root):
            raise ValueError(f"no local shards in {root}")
        return
    with dataset_lock(root):
        current = active_root(root)
        selection = _receipt(current, "fetch.yaml")
        if selection:
            if selection["request"]["repo"] != repo:
                raise ValueError(f"{root} contains a selection from {selection['request']['repo']}")
            return _restore_selection(root, selection["request"], revision)
        saved = _receipt(current, "download.yaml")
        if saved and saved["request"]["repo"] != repo:
            raise ValueError(f"{root} contains another Hub dataset")
        reusable, complete = _available(current, saved)
        pinned = saved.get("revision")
        requested = _requested_commit(repo, revision, saved)
        if complete and (current / "config.yaml").is_file() and (revision is None or pinned):
            return
        if not saved and current != Path(root):
            raise ValueError(f"locally prepared dataset {root}: rebuild it from its preparation config")
        manifest = current / "manifest.parquet"
        if not requested and manifest.is_file() and _receipt(current, "config.yaml").get("hf_repo") == repo:
            requested = snapshot_revision(current, {"manifest.parquet": sha256(manifest)})
        revision = requested or commit(repo)
        with new_version(root) as stage:
            def get(name):
                return hub.hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=stage)

            rows = pq.read_table(get("manifest.parquet")).to_pylist()
            get("config.yaml")
            files = inventory(stage)
            needed = []
            for path in files:
                if pinned and path.name in reusable:
                    link_or_copy(current / "frames" / path.name, path)
                else:
                    needed.append(f"frames/{path.name}")
            if needed:
                hub.snapshot_download(repo, local_dir=stage, repo_type="dataset", revision=revision, allow_patterns=needed)
            for path, (_, _, digest) in files.items():
                if digest and sha256(path) != digest:
                    raise ValueError(f"source checksum mismatch: {path.name}")
            write_manifest(stage, rows)
            shutil.rmtree(stage / ".cache", ignore_errors=True)  # Hub local_dir bookkeeping
            receipt = {"request": {"repo": repo}, "revision": revision, "manifest_sha256": sha256(stage / "manifest.parquet"),
                       "extras": {"config.yaml": sha256(stage / "config.yaml")}}
            (stage / "download.yaml").write_text(yaml.safe_dump(receipt))
