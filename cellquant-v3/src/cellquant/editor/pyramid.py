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

Building, coarse levels first. A build writes into the pyramid's own folder:

* ``meta.partial.json`` (the same fields as ``meta.json``), written before any
  level file, so a reader can show the levels that are already there;
* each level as ``L{n}.bin.part-<token>``, renamed to ``L{n}.bin`` once whole
  (an ``L{n}.bin`` is always complete), coarsest first, level 0 last;
* ``meta.json`` last. Only ``meta.json`` marks a finished pyramid.

A cancelled or killed build leaves whole coarse levels and ``meta.partial.json``
behind; the next build of the same key keeps those (the key names one exact
source file) and writes only what is missing. ``.part-`` files of a build that
died are deleted by a later build once they are stale.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from cellquant import paths
from cellquant.tiles.thumbnail import imagej_auto_limits, u16_auto_limits

FORMAT_VERSION = 1
TILE = 512
META = "meta.json"
PARTIAL = "meta.partial.json"
# The editor opens as soon as every level whose longer side is at most this is written; level 0
# and the other fine levels follow in the background. An image this size or smaller is built
# whole before the editor opens.
COARSE_SIDE = 4096
# A .part file (or an unfinished folder) untouched this long belongs to a build that died.
STALE_PART_S = 600.0

Loader = Callable[[], np.ndarray]
Wait = Literal["coarse", "full"]

# Test hook: called as (level, tile_row) after each row of tiles is written.
_row_written: Callable[[int, int], None] | None = None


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
    # The finest level already written: 0 once the pyramid is complete.
    ready_from: int = 0


class BuildCancelled(Exception):
    """The build was cancelled (the image was closed): nothing more is written."""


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


# ── arithmetic ───────────────────────────────────────────

_pool: ThreadPoolExecutor | None = None
_pool_guard = threading.Lock()


def _workers() -> ThreadPoolExecutor:
    """Shared pool for the band-sized pieces of a build (numpy releases the GIL in each). Only
    leaf jobs run on it, so a build thread waiting on it never deadlocks."""
    global _pool
    with _pool_guard:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=max(2, min(16, os.cpu_count() or 2)),
                                       thread_name_prefix="pyramid-band")
        return _pool


def _bands(n: int, parts: int, step: int = 1) -> list[tuple[int, int]]:
    """Split ``range(n)`` into about ``parts`` runs whose starts are multiples of ``step``."""
    size = max(step, -(-n // max(1, parts)))
    size += (-size) % step
    return [(a, min(n, a + size)) for a in range(0, n, size)]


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


def _downsample_par(a: np.ndarray, dtype: str) -> np.ndarray:
    """`_downsample` in row bands on the shared pool (the same result: bands start on even rows,
    so only the last one can have the odd row to replicate)."""
    h, w = a.shape
    if h * w < 1 << 20:
        return _downsample(a, dtype)
    out = np.empty(((h + 1) // 2, (w + 1) // 2), dtype=np.uint16 if dtype == "u16" else np.float32)

    def band(r: tuple[int, int]) -> None:
        out[r[0] // 2:(r[1] + 1) // 2] = _downsample(a[r[0]:r[1]], dtype)

    list(_workers().map(band, _bands(h, 16, step=2)))
    return out


def _band_hist(band: np.ndarray) -> np.ndarray:
    """65536-bin histogram (int64 counts) of a uint16 band of at most 2**23 pixels.

    OpenCV's counter releases the GIL (numpy's bincount holds it, so bands would not run in
    parallel); its float32 counts are exact up to 2**24, above any band's size.
    """
    band = np.ascontiguousarray(band)
    if _cv2 is not None:
        return _cv2.calcHist([band], [0], None, [1 << 16], [0, 1 << 16]).reshape(-1).astype(np.int64)
    return np.bincount(band.reshape(-1), minlength=1 << 16)


try:  # shipped with the engine (cellpose needs it); numpy is the fallback
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None


def _u16_hist(img: np.ndarray) -> np.ndarray:
    """65536-bin histogram of a uint16 plane, counted in row bands on the shared pool."""
    if img.size < 1 << 20:
        return np.bincount(np.asarray(img).reshape(-1), minlength=1 << 16)
    rows_per_band = max(1, (1 << 23) // max(1, img.shape[1]))
    bands = _bands(img.shape[0], -(-img.shape[0] // rows_per_band))
    return np.sum(list(_workers().map(lambda r: _band_hist(np.asarray(img[r[0]:r[1]])), bands)), axis=0)


def _u16_auto_limits(img: np.ndarray, hist: np.ndarray | None = None) -> tuple[float, float]:
    """`imagej_auto_limits` of a uint16 plane, from its histogram (see `u16_auto_limits`)."""
    return u16_auto_limits(img, hist)


def _display_limits(img: np.ndarray, hist: np.ndarray | None = None) -> tuple[float, float]:
    """ImageJ auto limits over the finite pixels (NaN/inf would poison meta.json)."""
    if img.dtype == np.uint16 and img.size:
        return _u16_auto_limits(img, hist)
    if img.dtype.kind == "f":
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            return 0.0, 1.0
        img = finite
    return imagej_auto_limits(img)


def _plane_range(img: np.ndarray, hist: np.ndarray | None = None) -> tuple[float, float]:
    """Min and max over the finite pixels; (0.0, 1.0) when there are none."""
    if hist is not None and img.size:
        nz = np.flatnonzero(hist)
        return float(nz[0]), float(nz[-1])
    if img.dtype.kind == "f":
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            return 0.0, 1.0
        img = finite
    if img.size == 0:
        return 0.0, 1.0
    return float(img.min()), float(img.max())


def _geometry(height: int, width: int) -> list[dict]:
    levels = []
    h, w = height, width
    while True:
        levels.append({"width": w, "height": h, "cols": -(-w // TILE), "rows": -(-h // TILE)})
        if max(h, w) <= TILE:
            return levels
        h, w = (h + 1) // 2, (w + 1) // 2


def _level_bytes(level: dict, itemsize: int) -> int:
    return level["cols"] * level["rows"] * TILE * TILE * itemsize


def _coarse_target(levels: list[dict]) -> int:
    """The finest level the editor waits for: the first whose longer side is at most COARSE_SIDE."""
    for n, lv in enumerate(levels):
        if max(lv["width"], lv["height"]) <= COARSE_SIDE:
            return n
    return len(levels) - 1


# ── writing ──────────────────────────────────────────────


def _row_slab(a: np.ndarray, r: int, cols: int, np_dtype: str) -> np.ndarray:
    """Tile row ``r`` of ``a`` as ``cols`` consecutive 512x512 slots, zero-padded."""
    w = a.shape[1]
    strip = np.zeros((TILE, cols * TILE), dtype=np_dtype)
    part = a[r * TILE:(r + 1) * TILE]
    strip[: part.shape[0], :w] = part
    return np.ascontiguousarray(strip.reshape(TILE, cols, TILE).transpose(1, 0, 2))


def _write_level(path: Path, a: np.ndarray, np_dtype: str, level: int = 0,
                 build: "_Build | None" = None) -> tuple[int, int]:
    """Write the level's tiles as one row-major run of 512x512 slots, one row of tiles at a time
    (no copy of the whole level). Rows are cut on the shared pool a few ahead of the writer.
    Stops with `BuildCancelled` before the next row once ``build`` is cancelled.
    Returns (cols, rows)."""
    h, w = a.shape
    rows, cols = -(-h // TILE), -(-w // TILE)
    pool = _workers() if rows > 2 else None
    ahead: deque = deque()
    queued = 0
    with open(path, "wb") as f:
        for r in range(rows):
            if build is not None and build.cancel.is_set():
                for job in ahead:
                    job.cancel()
                raise BuildCancelled()
            if pool is None:
                slab = _row_slab(a, r, cols, np_dtype)
            else:
                while queued < rows and queued < r + 4:
                    ahead.append(pool.submit(_row_slab, a, queued, cols, np_dtype))
                    queued += 1
                slab = ahead.popleft().result()
            f.write(slab.data)
            if build is not None:
                build.add_done(slab.nbytes)
            if _row_written is not None:
                _row_written(level, r)
    return cols, rows


def _replace_json(path: Path, data: dict) -> None:
    """Write ``path`` whole or not at all."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _clear_stale_parts(directory: Path) -> None:
    now = time.time()
    for p in list(directory.glob("*.part-*")) + list(directory.glob("*.tmp-*")):
        try:
            if now - p.stat().st_mtime > STALE_PART_S:
                p.unlink()
        except OSError:
            pass


def _whole(directory: Path, n: int, level: dict, itemsize: int) -> bool:
    try:
        return (directory / f"L{n}.bin").stat().st_size == _level_bytes(level, itemsize)
    except OSError:
        return False


def _read_partial(directory: Path) -> dict | None:
    try:
        meta = json.loads((directory / PARTIAL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    need = {"version", "width", "height", "dtype", "tile", "levels",
            "display_min", "display_max", "plane_min", "plane_max"}
    if not isinstance(meta, dict) or not need <= meta.keys():
        return None
    if meta["version"] != FORMAT_VERSION or meta["tile"] != TILE:
        return None
    return meta


def _build_into(dest: Path, img: np.ndarray, source: str, build: "_Build | None" = None) -> dict:
    """Write the pyramid of a 2D plane into ``dest``, coarse levels first, keeping whole levels a
    cancelled or killed build left there. Sets ``build.coarse`` once the levels down to the coarse
    target are written. Returns the meta dict (also written as ``meta.json``, last)."""
    if img.ndim != 2:
        raise ValueError(f"expected a 2D plane, got shape {img.shape}")
    dtype = "u16" if img.dtype == np.uint16 else "f32"
    np_dtype = "<u2" if dtype == "u16" else "<f4"
    itemsize = np.dtype(np_dtype).itemsize
    height, width = img.shape
    levels = _geometry(height, width)
    target = _coarse_target(levels)
    _clear_stale_parts(dest)

    meta = _read_partial(dest)
    if meta is not None and (meta["width"], meta["height"], meta["dtype"], meta["levels"]) != (
            width, height, dtype, levels):
        meta = None
    if meta is None:
        # Level files without a partial meta to vouch for them are not this build's: start clean.
        for p in dest.glob("L*.bin"):
            p.unlink()
    whole = [meta is not None and _whole(dest, n, lv, itemsize) for n, lv in enumerate(levels)]
    if build is not None:
        with build.guard:
            build.total = sum(_level_bytes(lv, itemsize) for lv in levels)
            build.done_bytes = sum(_level_bytes(lv, itemsize) for n, lv in enumerate(levels) if whole[n])

    plane = img.astype(np_dtype, copy=False)
    arrays: list[np.ndarray | None] = [plane] + [None] * (len(levels) - 1)
    hist_job = None
    if meta is None and dtype == "u16" and plane.size:
        hist_job = _workers().submit(_u16_hist, plane)  # counted while the levels are computed
    if not all(whole[1:]):
        for n in range(1, len(levels)):
            arrays[n] = _downsample_par(arrays[n - 1], dtype)
    if meta is None:
        hist = hist_job.result() if hist_job is not None else None
        lo, hi = _display_limits(plane, hist)
        plane_lo, plane_hi = _plane_range(plane, hist)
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
        _replace_json(dest / PARTIAL, meta)

    token = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    for n in range(len(levels) - 1, -1, -1):
        if not whole[n]:
            part = dest / f"L{n}.bin.part-{token}"
            try:
                _write_level(part, arrays[n], np_dtype, n, build)
                os.replace(part, dest / f"L{n}.bin")
            finally:
                try:
                    part.unlink()
                except OSError:
                    pass
        if n:
            arrays[n] = None
        if build is not None:
            build.level_ready(n, meta)
            if n == target and n:
                build.coarse.set()  # (a pyramid built whole before the editor opens is set when finished)
            if n and build.cancel.is_set():
                raise BuildCancelled()

    _replace_json(dest / META, meta)
    try:
        (dest / PARTIAL).unlink()
    except OSError:
        pass
    return meta


def write_pyramid(img: np.ndarray, dest: Path, source: str) -> dict:
    """Write the whole pyramid of a 2D plane into the existing folder ``dest``.

    Returns the meta dict (also written as ``meta.json``, last).
    """
    return _build_into(dest, img, source)


def _info(directory: Path, meta: dict, ready_from: int = 0) -> PyramidInfo:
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
        ready_from=ready_from,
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


# ── builds in the background ─────────────────────────────


class _Build:
    """One pyramid being built on its own thread."""

    def __init__(self, directory: Path, source: Path, load: Loader, foreground: bool):
        self.dir = directory
        self.source = source
        self.load = load
        self.foreground = foreground
        self.cancel = threading.Event()
        self.coarse = threading.Event()
        self.done = threading.Event()
        self.error: BaseException | None = None
        self.result: PyramidInfo | None = None
        self.meta: dict | None = None
        self.ready_from: int | None = None
        self.total = 0
        self.done_bytes = 0
        self.guard = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"pyramid-{directory.name}")

    def add_done(self, n: int) -> None:
        with self.guard:
            self.done_bytes += n

    def level_ready(self, n: int, meta: dict) -> None:
        with self.guard:
            self.meta = meta
            self.ready_from = n

    def info(self) -> PyramidInfo:
        with self.guard:
            if self.result is not None:
                return self.result
            assert self.meta is not None and self.ready_from is not None
            return _info(self.dir, self.meta, self.ready_from)

    def progress(self) -> dict:
        with self.guard:
            complete = self.result is not None
            failed = self.error is not None and not isinstance(self.error, BuildCancelled)
            return {
                "dir": str(self.dir),
                "ready_from": 0 if complete else self.ready_from,
                "done_bytes": self.total if complete else self.done_bytes,
                "total_bytes": self.total,
                "complete": complete,
                "cancelled": self.cancel.is_set() and not complete,
                "error": str(self.error) if failed else None,
            }

    def _run(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            img = self.load()
            if self.cancel.is_set():
                raise BuildCancelled()
            meta = _build_into(self.dir, img, str(self.source), self)
            del img
            with self.guard:
                self.result = _info(self.dir, meta)
        except BaseException as exc:  # handed to whoever waits
            with self.guard:
                self.error = exc
        finally:
            self.coarse.set()
            self.done.set()
            with _builds_changed:
                if _builds.get(str(self.dir)) is self:
                    del _builds[str(self.dir)]
                _builds_changed.notify_all()


_builds: dict[str, _Build] = {}
_builds_guard = threading.Lock()
_builds_changed = threading.Condition(_builds_guard)


def _start(root: Path, source: Path, variant: str, load: Loader, foreground: bool) -> PyramidInfo | _Build:
    """The finished pyramid, or the build that is making it (started here if none is running)."""
    final = root / pyramid_key(source, variant)
    while True:
        ready = _read_ready(final)
        if ready is not None:
            return ready
        with _builds_guard:
            build = _builds.get(str(final))
            if build is None:
                build = _Build(final, source, load, foreground)
                _builds[str(final)] = build
                build.thread.start()
                return build
            if not build.cancel.is_set():
                build.foreground = build.foreground or foreground
                return build
        build.thread.join()  # a cancelled build is ending: start a fresh one after it


def _wait(build: _Build, wait: Wait) -> PyramidInfo:
    (build.coarse if wait == "coarse" else build.done).wait()
    with build.guard:
        error, coarse_written, finished = build.error, build.ready_from is not None, build.result is not None
    if error is not None and (wait == "full" or not coarse_written):
        raise error
    if wait == "full" and not finished:
        raise BuildCancelled()
    return build.info()


def ensure_pyramids(items: list[tuple[Path, str, Loader]], wait: Wait = "full") -> list[PyramidInfo]:
    """The pyramids of these sources, built in parallel where absent.

    ``wait="coarse"`` returns as soon as each has its coarse levels (``ready_from`` > 0 while the
    finer levels are still being built in the background); ``"full"`` waits for whole pyramids.
    """
    root = paths.pyramid_cache_dir()
    started = [_start(root, Path(s), v, load, foreground=True) for s, v, load in items]
    return [s if isinstance(s, PyramidInfo) else _wait(s, wait) for s in started]


def ensure_pyramid(source: Path, variant: str, load: Loader, wait: Wait = "full") -> PyramidInfo:
    """The pyramid of ``source`` for ``variant``, built from ``load()`` if absent."""
    return ensure_pyramids([(Path(source), variant, load)], wait)[0]


def build_progress(dirs: list[str]) -> list[dict]:
    """How far the builds of these pyramid folders are. A folder no build is writing is reported
    ``complete`` when it has its ``meta.json``, and as not building (``cancelled``) otherwise."""
    out = []
    for d in dirs:
        with _builds_guard:
            build = _builds.get(str(Path(d)))
        if build is not None:
            out.append(build.progress())
            continue
        complete = (Path(d) / META).is_file()
        out.append({"dir": d, "ready_from": 0 if complete else None, "done_bytes": 0, "total_bytes": 0,
                    "complete": complete, "cancelled": not complete, "error": None})
    return out


def cancel_builds(dirs: list[str], timeout: float = 30.0) -> int:
    """Stop the builds of these pyramid folders and wait for their threads to end. Whole levels
    they wrote stay for the next build to reuse. Returns how many builds were stopped."""
    with _builds_guard:
        builds = [b for d in dirs if (b := _builds.get(str(Path(d)))) is not None]
    for b in builds:
        b.cancel.set()
    deadline = time.monotonic() + timeout
    for b in builds:
        b.thread.join(max(0.0, deadline - time.monotonic()))
    return len(builds)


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
            # The open image's own build goes first: warming waits for it to finish.
            with _builds_changed:
                _builds_changed.wait_for(lambda: not any(b.foreground for b in _builds.values()), 60)
            started = _start(root, source, variant, load, foreground=False)
            if isinstance(started, _Build):
                started.done.wait()
                if started.error is not None and not isinstance(started.error, BuildCancelled):
                    raise started.error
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
    """Block until the warm-up queue is empty and no build is running (for tests and shutdown)."""
    deadline = time.monotonic() + timeout
    with _idle:
        while _pending:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _idle.wait(left)
    with _builds_changed:
        while _builds:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _builds_changed.wait(left)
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
    """When the pyramid was last used: its meta.json, else its newest file (an unfinished build)."""
    try:
        return (directory / META).stat().st_mtime
    except OSError:
        pass
    newest = 0.0
    try:
        newest = directory.stat().st_mtime
        for p in directory.iterdir():
            newest = max(newest, p.stat().st_mtime)
    except OSError:
        pass
    return newest


def prune_pyramid_cache(max_bytes: int) -> int:
    """Delete least-recently-used pyramids until the cache fits ``max_bytes``.

    Skipped: a directory that cannot be deleted, one a build in this process is writing, and an
    unfinished one written to in the last few minutes (another window may be building it).
    Returns the bytes freed.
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
    now = time.time()
    for used, child, size in sorted(entries, key=lambda e: e[0]):
        if total - freed <= max_bytes:
            break
        with _builds_guard:
            building = str(child) in _builds
        if building or (not (child / META).exists() and now - used < STALE_PART_S):
            continue
        shutil.rmtree(child, ignore_errors=True)
        if not child.exists():
            freed += size
    return freed
