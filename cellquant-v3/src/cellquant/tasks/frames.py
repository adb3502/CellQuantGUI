"""Per-image result frames: what an update reads back instead of recomputing.

A quantification run stores each image's rows (exactly as it appends them to
the combined table, before the cross-image outlier and JC-1 steps) in
``results/per_image/<32 hex>.parquet`` and lists them in
``results/per_image/manifest.json``::

    {"version": 1, "params_sha": "<sha256>", "at": "<iso>",
     "images": {cond: {base: {"mask_fp": {"size", "mtime_ns"} | null,
                               "nuclear_fp": {...} | null,
                               "params_sha": "<sha256>", "rows": int,
                               "file": "<32 hex>.parquet" | null,
                               "file_sha256": "<sha256>" | null}}}}

The video analysis keeps the same layout under ``results/video_per_video``
(``<32 hex>_traces.parquet`` / ``<32 hex>_summary.parquet``).

The output folder is shared: everything read back is checked (a plain file,
not a link; a bounded size; the content hash the manifest recorded; the row
count). Anything that does not check out is simply not reused, so the image is
recomputed. Every write goes to an exclusively created temp file that replaces
the target in one step.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import stat
from pathlib import Path
from typing import Optional

QUANT_SUBDIR = "per_image"
VIDEO_SUBDIR = "video_per_video"
MANIFEST = "manifest.json"
VERSION = 1

MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_FRAME_BYTES = 1024 * 1024 * 1024
_FRAME_NAME = re.compile(r"[0-9a-f]{32}(_traces|_summary)?\.parquet")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def canonical_sha(obj) -> str:
    """sha256 of the canonical JSON of ``obj`` (sorted keys, no spaces)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def array_sha(arr) -> Optional[str]:
    if arr is None:
        return None
    import numpy as np

    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _plain_file(st) -> bool:
    reparse = getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode) and not reparse


def file_fp(path) -> Optional[dict]:
    """``{"size", "mtime_ns"}`` of a plain file, or None (missing, a link, unreadable)."""
    if path is None:
        return None
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not _plain_file(st):
        return None
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def replace_retrying(tmp: Path, target: Path, timeout: float = 10.0) -> None:
    from cellquant.editor.state import replace_retrying as _replace

    _replace(tmp, target, timeout)


def write_bytes_atomically(target: Path, data: bytes) -> None:
    """``data`` to an exclusively created temp file beside ``target``,
    fsynced, then ``os.replace``: a reader sees the old file or the new one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace_retrying(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def parquet_bytes(df) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


class FrameStore:
    """One folder of frames plus its manifest (see the module doc)."""

    def __init__(self, directory, subdir: str):
        self.dir = Path(directory) / "results" / subdir

    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST

    @staticmethod
    def frame_name(key, suffix: str = "") -> str:
        """A name derived from everything the frame depends on, so a frame
        made from other inputs never takes this one's place."""
        return f"{canonical_sha(key)[:32]}{suffix}.parquet"

    def write_frame(self, name: str, df) -> str:
        """Store ``df``; returns the sha256 of the bytes written."""
        if not _FRAME_NAME.fullmatch(name):
            raise ValueError(f"not a frame name: {name!r}")
        data = parquet_bytes(df)
        write_bytes_atomically(self.dir / name, data)
        return hashlib.sha256(data).hexdigest()

    def read_frame(self, name, sha256, rows):
        """The frame, or None when it is not exactly the one recorded."""
        import pandas as pd

        if not isinstance(name, str) or not _FRAME_NAME.fullmatch(name):
            return None
        if not isinstance(sha256, str) or not _HEX64.fullmatch(sha256):
            return None
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
            return None
        path = self.dir / name
        try:
            st = os.lstat(path)
            if not _plain_file(st) or st.st_size > MAX_FRAME_BYTES:
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if hashlib.sha256(data).hexdigest() != sha256:
            return None
        try:
            df = pd.read_parquet(io.BytesIO(data))
        except Exception:  # noqa: BLE001 - not a frame we can use
            return None
        return df if len(df) == rows else None

    def read_manifest(self) -> Optional[dict]:
        """The manifest, or None when there is none that checks out."""
        try:
            st = os.lstat(self.manifest_path)
            if not _plain_file(st) or st.st_size > MAX_MANIFEST_BYTES:
                return None
            data = json.loads(self.manifest_path.read_bytes().decode("utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return None
        images = data.get("images")
        if not isinstance(images, dict) or not all(isinstance(v, dict) for v in images.values()):
            return None
        if not isinstance(data.get("params_sha"), str):
            return None
        return data

    def write_manifest(self, manifest: dict) -> None:
        data = json.dumps(manifest, indent=1, sort_keys=True, default=str).encode("utf-8")
        write_bytes_atomically(self.manifest_path, data)

    def remove_manifest(self) -> None:
        try:
            st = os.lstat(self.manifest_path)
        except OSError:
            return
        if _plain_file(st):
            try:
                self.manifest_path.unlink()
            except OSError:
                pass

    def prune(self, keep: set) -> None:
        """Delete frame files the manifest no longer names (plain files with
        a frame name only; links and anything else are left alone)."""
        try:
            names = os.listdir(self.dir)
        except OSError:
            return
        for name in names:
            if name in keep or not _FRAME_NAME.fullmatch(name):
                continue
            path = self.dir / name
            try:
                if _plain_file(os.lstat(path)):
                    path.unlink()
            except OSError:
                pass


def entry_of(manifest: Optional[dict], cond: str, base: str) -> Optional[dict]:
    if not manifest:
        return None
    entry = manifest["images"].get(cond, {}).get(base)
    return entry if isinstance(entry, dict) else None
