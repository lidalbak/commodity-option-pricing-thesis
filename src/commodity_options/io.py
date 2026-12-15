"""Small file helpers shared by the pipeline: hashing, atomic writes and JSON."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

import polars as pl


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value):
    """Hash of a JSON value that does not depend on key order or whitespace."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def load_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def atomic_write(path, writer):
    """Write to a temporary file in the same folder, then rename it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda stream: stream.write(data))


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temporary, compression="zstd")
    temporary.replace(path)


def code_revision():
    """Git commit of this checkout, recorded with every run."""
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unavailable", "git_dirty": True}
    return {"git_commit": commit, "git_dirty": dirty}


def dataset_fingerprint(path):
    """Hash of every file in a dataset folder, so runs can record which data they used."""
    path = Path(path)
    files = {
        str(item.relative_to(path)): file_hash(item)
        for item in sorted(path.rglob("*"))
        if item.is_file() and not item.name.startswith(".")
    }
    return canonical_sha256(files)


def read_frames(paths):
    return pl.concat([pl.read_parquet(path) for path in paths], how="vertical_relaxed")
