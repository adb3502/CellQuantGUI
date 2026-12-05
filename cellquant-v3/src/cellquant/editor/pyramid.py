"""Tiled image pyramids for the ROI editor (format v1).

A pyramid lives in ``<cache>/pyramids/<key>/``:

* ``meta.json``: ``{"version", "width", "height", "dtype", "tile", "levels",
  "display_min", "display_max", "plane_min", "plane_max", "source"}``.
  ``dtype`` is ``"u16"`` or ``"f32"``; ``levels`` is a list of
  ``{"width", "height", "cols", "rows"}``; ``plane_min`` / ``plane_max`` are the
  finite min / max of the level-0 plane (0.0 / 1.0 when no pixel is finite).
  A version-1 ``meta.json`` without the plane range (written before it was
  added) counts as absent, so that pyramid is rebuilt.
* ``L{n}.bin``: level n's tiles in row-major order (row, then column). Each
  tile is a full 512x512 little-endian slot, zero-padded past the image edge.
  Row 0 is the top of the image.

Level n+1 is the 2x2 mean of level n (an odd last row or column is replicated;
u16 uses ``(a+b+c+d+2)//4``, f32 the float mean). The last level is the first
whose longer side is at most 512 pixels.

The directory is built as ``<key>.tmp-<pid>`` and renamed into place, and a
directory without ``meta.json`` is never used.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from cellquant import paths
from cellquant.tiles.thumbnail import imagej_auto_limits

FORMAT_VERSION = 1
TILE = 512
META = "meta.json"

Loader = Callable[[], np.ndarray]


@dataclass(frozen=True)
class PyramidInfo:
    dir: Path
    width: int
    height: int
    dtype: str
    levels: int
    display_min: float
    display_max: float
    plane_min: float
    plane_max: float


def pyramid_key(source: Path, variant: str) -> str:
    """Identifies one pyramid: changes whenever the source file does."""
    st = os.stat(source)
    parts = [
        os.path.normcase(os.path.abspath(str(source))),
        str(st.st_size),
        str(st.st_mtime_ns),
        variant,
        str(FORMAT_VERSION),
    ]
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


# ── building ─────────────────────────────────────────────


def _downsample(a: np.ndarray, dtype: str) -> np.ndarray:
    """2x2 mean, replicating an odd last row or column."""
    h, w = a.shape
    if h % 2:
        a = np.concatenate([a, a[-1:, :]], axis=0)
    if w % 2:
        a = np.concatenate([a, a[:, -1:]], axis=1)
    p, q, r, s = a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]
    if dtype == "u16":
        total = p.astype(np.uint32) + q + r + s + 2
        return (total // 4).astype(np.uint16)
    return (p + q + r + s) / np.float32(4)


def _write_level(path: Path, a: np.ndarray, np_dtype: str) -> tuple[int, int]:
    """Write the level's tiles as one row-major run of 512x512 slots, one row of tiles at a time
    (no copy of the whole level). Returns (cols, rows)."""
    h, w = a.shape
    rows, cols = -(-h // TILE), -(-w // TILE)
    strip = np.zeros((TILE, cols * TILE), dtype=np_dtype)
    with open(path, "wb") as f:
        for r in range(rows):
            part = a[r * TILE:(r + 1) * TILE]
            strip[:] = 0
            strip[: part.shape[0], :w] = part
            f.write(np.ascontiguousarray(strip.reshape(TILE, cols, TILE).transpose(1, 0, 2)).data)
    return cols, rows


def _u16_auto_limits(img: np.ndarray) -> tuple[float, float]:
    """`imagej_auto_limits` of a uint16 plane from its histogram: the same numbers (numpy's linear
    percentile, from the order statistics the cumulative histogram gives) without a float64 copy and
    a sort of every pixel (5 s and 2 GB for a 16k plane; this is about 0.5 s)."""
    flat = img.reshape(-1)
    n = flat.size
    cdf = np.cumsum(np.bincount(flat, minlength=1 << 16))

    def order_stat(k: int) -> float:  # the k-th smallest pixel (0-based)
        return float(np.searchsorted(cdf, k, side="right"))

    def percentile(q: float) -> float:
        pos = q / 100.0 * (n - 1)
        lo = int(np.floor(pos))
        a = order_stat(lo)
        if lo + 1 >= n:
            return a
        b = order_stat(lo + 1)
        # numpy's linear interpolation (its _lerp): a + (b - a) * t, from the other end when t >= 0.5.
        t = pos - lo
        d = b - a
        return float(b - d * (1 - t)) if t >= 0.5 else float(a + d * t)

    p_low, p_high = percentile(0.35), percentile(99.65)
    if p_high <= p_low:
        nz = np.flatnonzero(cdf)
        p_low, p_high = float(nz[0]), float(np.searchsorted(cdf, n - 1, side="right"))
    return p_low, p_high


def _display_limits(img: np.ndarray) -> tuple[float, float]:
    """ImageJ auto limits over the finite pixels (NaN/inf would poison meta.json)."""
    if img.dtype == np.uint16 and img.size:
        return _u16_auto_limits(img)
    if img.dtype.kind == "f":
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            return 0.0, 1.0
        img = finite
    return imagej_auto_limits(img)


def _plane_range(img: np.ndarray) -> tuple[float, float]:
    """Min and max over the finite pixels; (0.0, 1.0) when there are none."""
    if img.dtype.kind == "f":
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            return 0.0, 1.0
        img = finite
    if img.size == 0:
        return 0.0, 1.0
    return float(img.min()), float(img.max())


def write_pyramid(img: np.ndarray, dest: Path, source: str) -> dict:
    """Write the pyramid of a 2D plane into the existing folder ``dest``.

    Returns the meta dict (also written as ``meta.json``, last).
    """
    if img.ndim != 2:
        raise ValueError(f"expected a 2D plane, got shape {img.shape}")
    dtype = "u16" if img.dtype == np.uint16 else "f32"
    np_dtype = "<u2" if dtype == "u16" else "<f4"
    lo, hi = _display_limits(img)
    plane_lo, plane_hi = _plane_range(img)
    level = img.astype(np_dtype, copy=False)
    height, width = level.shape

    levels = []
    n = 0
    while True:
        cols, rows = _write_level(dest / f"L{n}.bin", level, np_dtype)
        h, w = level.shape
        levels.append({"width": w, "height": h, "cols": cols, "rows": rows})
        if max(h, w) <= TILE:
            break
        level = _downsample(level, dtype)
        n += 1

    meta = {
        "version": FORMAT_VERSION,
        "width": width,
        "height": height,
        "dtype": dtype,
        "tile": TILE,
        "levels": levels,
        "display_min": lo,
        "display_max": hi,
        "plane_min": plane_lo,
        "plane_max": plane_hi,
        "source": source,
    }
    (dest / META).write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _info(directory: Path, meta: dict) -> PyramidInfo:
    return PyramidInfo(
        dir=directory,
        width=meta["width"],
        height=meta["height"],
        dtype=meta["dtype"],
        levels=len(meta["levels"]),
        display_min=meta["display_min"],
        display_max=meta["display_max"],
        plane_min=meta["plane_min"],
        plane_max=meta["plane_max"],
    )


def _read_ready(directory: Path) -> PyramidInfo | None:
    """The finished pyramid in ``directory``, touched as just used; else None."""
    meta_path = directory / META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "plane_min" not in meta or "plane_max" not in meta:
        return None  # written before the plane range existed: rebuild
    try:
        os.utime(meta_path, None)
    except OSError:
        pass  # a read-only cache still serves
    return _info(directory, meta)


_key_locks: dict[str, threading.Lock] = {}
_key_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _key_locks_guard:
        return _key_locks.setdefault(str(path), threading.Lock())


def _ensure(root: Path, source: Path, variant: str, load: Loader) -> PyramidInfo:
    final = root / pyramid_key(source, variant)
    with _lock_for(final):
        ready = _read_ready(final)
        if ready is not None:
            return ready

        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"{final.name}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            write_pyramid(load(), tmp, str(source))
            if final.exists():
                # Leftover from an interrupted build (no meta.json), or a
                # build another process finished while this one worked.
                ready = _read_ready(final)
                if ready is not None:
                    return ready
                shutil.rmtree(final, ignore_errors=True)
            try:
                os.replace(tmp, final)
            except OSError:
                ready = _read_ready(final)
                if ready is None:
                    raise
                return ready
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        ready = _read_ready(final)
        assert ready is not None
        return ready


def ensure_pyramid(source: Path, variant: str, load: Loader) -> PyramidInfo:
    """The pyramid of ``source`` for ``variant``, built from ``load()`` if absent."""
    return _ensure(paths.pyramid_cache_dir(), Path(source), variant, load)


# ── background warming ───────────────────────────────────

_jobs: "queue.Queue[tuple[tuple[str, str], Path, Path, str, Loader]]" = queue.Queue()
_pending: set[tuple[str, str]] = set()
_pending_guard = threading.Lock()
_worker: threading.Thread | None = None
_idle = threading.Condition(_pending_guard)


def _work() -> None:
    while True:
        marker, root, source, variant, load = _jobs.get()
        try:
            _ensure(root, source, variant, load)
        except Exception as exc:  # warming is best effort
            print(f"[CellQuant] Pyramid warm-up failed for {source}: {exc}")
        finally:
            with _idle:
                _pending.discard(marker)
                _idle.notify_all()


def _key_or_empty(source: Path, variant: str) -> str:
    try:
        return pyramid_key(source, variant)
    except OSError:
        return ""


def warm_async(jobs: list[tuple[Path, str, Loader]]) -> None:
    """Build these pyramids on one background worker; duplicates are skipped."""
    global _worker
    root = paths.pyramid_cache_dir()  # fixed now: the worker outlives the request
    for source, variant, load in jobs:
        source = Path(source)
        key = _key_or_empty(source, variant)
        if not key:
            continue
        marker = (str(root), key)
        with _pending_guard:
            if marker in _pending or (root / key / META).exists():
                continue
            _pending.add(marker)
            if _worker is None or not _worker.is_alive():
                _worker = threading.Thread(target=_work, daemon=True, name="pyramid-warm")
                _worker.start()
        _jobs.put((marker, root, source, variant, load))


def wait_idle(timeout: float = 30.0) -> bool:
    """Block until the warm-up queue is empty (for tests and shutdown)."""
    deadline = time.monotonic() + timeout
    with _idle:
        while _pending:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _idle.wait(left)
    return True


# ── pruning ──────────────────────────────────────────────


def _tree_size(directory: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(directory):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _last_used(directory: Path) -> float:
    try:
        return (directory / META).stat().st_mtime
    except OSError:
        try:
            return directory.stat().st_mtime  # unfinished build
        except OSError:
            return 0.0


def prune_pyramid_cache(max_bytes: int) -> int:
    """Delete least-recently-used pyramids until the cache fits ``max_bytes``.

    A directory that cannot be deleted is skipped. Returns the bytes freed.
    """
    root = paths.cache_dir() / "pyramids"
    if not root.is_dir():
        return 0
    entries = []
    for child in root.iterdir():
        if child.is_dir():
            entries.append([_last_used(child), child, _tree_size(child)])
    total = sum(e[2] for e in entries)
    freed = 0
    for _used, child, size in sorted(entries, key=lambda e: e[0]):
        if total - freed <= max_bytes:
            break
        shutil.rmtree(child, ignore_errors=True)
        if not child.exists():
            freed += size
    return freed
