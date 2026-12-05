"""Server-side image rendering with ImageJ-quality auto-contrast."""

import os
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
from PIL import Image


try:  # shipped with the engine (cellpose needs it); numpy is the fallback
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

_band_pool: ThreadPoolExecutor | None = None
_band_pool_guard = threading.Lock()


def _bands_of(n_rows: int, row_pixels: int, max_pixels: int = 1 << 22) -> list[tuple[int, int]]:
    rows = max(1, max_pixels // max(1, row_pixels))
    return [(a, min(n_rows, a + rows)) for a in range(0, n_rows, rows)]


def _in_bands(fn, n_rows: int, row_pixels: int) -> list:
    """``fn((start, stop))`` over row bands of a plane, on a small shared pool for a large one
    (the numpy and OpenCV work in each releases the GIL)."""
    global _band_pool
    bands = _bands_of(n_rows, row_pixels)
    if len(bands) < 4:
        return [fn(b) for b in bands]
    with _band_pool_guard:
        if _band_pool is None:
            _band_pool = ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 2)),
                                            thread_name_prefix="render-band")
    return list(_band_pool.map(fn, bands))


def u16_histogram(img: np.ndarray) -> np.ndarray:
    """``np.bincount(img.ravel(), minlength=65536)`` of a uint16 plane, counted in row bands of at
    most 2**22 pixels (OpenCV's float32 counts are exact far beyond that)."""
    if img.ndim != 2 or img.size < 1 << 22:
        return np.bincount(np.asarray(img).reshape(-1), minlength=1 << 16)

    def count(r: tuple[int, int]) -> np.ndarray:
        band = np.ascontiguousarray(img[r[0]:r[1]])
        if _cv2 is not None:
            return _cv2.calcHist([band], [0], None, [1 << 16], [0, 1 << 16]).reshape(-1).astype(np.int64)
        return np.bincount(band.reshape(-1), minlength=1 << 16)

    return np.sum(_in_bands(count, img.shape[0], img.shape[1]), axis=0)


def _lookup(table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``table[idx]`` for a 2D index plane, in row bands."""
    if idx.ndim != 2 or idx.size < 1 << 22:
        return table[idx]
    out = np.empty(idx.shape + table.shape[1:], dtype=table.dtype)

    def fill(r: tuple[int, int]) -> None:
        out[r[0]:r[1]] = table[idx[r[0]:r[1]]]

    _in_bands(fill, idx.shape[0], idx.shape[1])
    return out


def u16_auto_limits(img: np.ndarray, hist: np.ndarray | None = None) -> tuple[float, float]:
    """`imagej_auto_limits` of a uint16 plane from its histogram: the same numbers (numpy's linear
    percentile, from the order statistics the cumulative histogram gives) without a float64 copy and
    a sort of every pixel (5 s and 2 GB for a 16k plane; this is about 0.5 s).

    ``hist``, when given, is the plane's 65536-bin histogram (``np.bincount``), already counted."""
    n = img.size
    if hist is None:
        hist = u16_histogram(img)
    cdf = np.cumsum(hist)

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


def imagej_auto_limits(img: np.ndarray) -> tuple[float, float]:
    """The (low, high) intensities ImageJ's "Auto" button would pick.

    0.35% saturation on each side. For a flat image the percentiles collapse,
    so the full min/max range is used; if that is flat too, low == high.
    """
    if img.dtype == np.uint16 and img.size:
        return u16_auto_limits(img)
    img_float = img.astype(np.float64)

    p_low, p_high = np.percentile(img_float, (0.35, 99.65))

    if p_high <= p_low:
        p_low = img_float.min()
        p_high = img_float.max()
    return float(p_low), float(p_high)


def imagej_auto_contrast(img: np.ndarray) -> np.ndarray:
    """
    ImageJ-style auto brightness/contrast.

    Uses 0.35% saturation on each side — same algorithm as
    ImageJ's "Auto" button in Brightness/Contrast dialog.
    Returns uint8 ready for display.
    """
    p_low, p_high = imagej_auto_limits(img)
    if p_high <= p_low:
        return np.zeros(img.shape, dtype=np.uint8)
    if img.dtype == np.uint16:
        # The same arithmetic on each of the 65 536 values once, then a lookup: no float64 copy of
        # the plane (2 GB for a 16k image).
        values = (np.arange(1 << 16, dtype=np.float64) - p_low) / (p_high - p_low)
        return _lookup((np.clip(values, 0.0, 1.0) * 255).astype(np.uint8), img)

    normalized = (img.astype(np.float64) - p_low) / (p_high - p_low)
    return (np.clip(normalized, 0.0, 1.0) * 255).astype(np.uint8)


def _apply_lut(gray_uint8: np.ndarray, hex_color: str) -> np.ndarray:
    """Apply a false-color LUT to a grayscale uint8 image.

    Returns an (H, W, 3) uint8 RGB array.
    """
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    # The float32 arithmetic on each of the 256 grey values once, then a lookup per pixel (the
    # float32 planes of a 16k image were 3 GB).
    f = np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0
    table = np.stack([(f * r).astype(np.uint8), (f * g).astype(np.uint8), (f * b).astype(np.uint8)], axis=-1)
    return _lookup(table, gray_uint8)


def save_atomically(pil_img: Image.Image, path: Path, fmt: str, **kwargs) -> None:
    """Save to a private temporary name, then rename into place: two renders of one file at once
    (the sidebar and the pre-renderer) never leave a torn file, and the last one wins."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        pil_img.save(tmp, fmt, **kwargs)
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Windows: the other render's file is being served. It is as good as this one.
            if not path.exists():
                raise
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def render_image(
    image_path: Path,
    output_path: Path,
    max_size: int = 0,
    quality: int = 95,
    color: str | None = None,
) -> Path:
    """
    Render a TIFF with ImageJ-identical auto-contrast.

    Args:
        max_size: If > 0, resize to fit within this many px (preview mode).
                  If 0, render at native resolution (full-res mode).
        quality: JPEG quality (95 for preview, 100 for full-res).
        color: Hex color (e.g. '#00FF00') for false-color LUT.
               None or '#FFFFFF' renders grayscale.
    """
    if output_path.exists():
        return output_path
    with _output_lock(output_path):
        if output_path.exists():  # another request rendered it meanwhile
            return output_path
        return _render(image_path, output_path, max_size, quality, color)


_output_locks: dict[str, threading.Lock] = {}
_output_locks_guard = threading.Lock()


def _output_lock(path: Path) -> threading.Lock:
    """One render per output file at a time: the sidebar and the pre-renderer ask for the same preview."""
    with _output_locks_guard:
        return _output_locks.setdefault(str(path), threading.Lock())


def _render(image_path: Path, output_path: Path, max_size: int, quality: int, color: str | None) -> Path:
    from cellquant.core.io.image_loader import load_image

    # A preview deliberately shows ONE representative frame of a
    # recording, so it opts out of the time-lapse guard explicitly
    # rather than being surprised by it.
    img = load_image(image_path, allow_timelapse=True)
    img_uint8 = imagej_auto_contrast(img)

    # Apply false-color LUT if requested (skip for white/gray = standard grayscale)
    if color and color.lstrip('#').upper() not in ('FFFFFF', 'FFF', 'CCCCCC'):
        rgb = _apply_lut(img_uint8, color)
        pil_img = Image.fromarray(rgb, mode='RGB')
    else:
        pil_img = Image.fromarray(img_uint8, mode='L')

    if max_size > 0 and max(pil_img.size) > max_size:
        pil_img.thumbnail((max_size, max_size), Image.LANCZOS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_atomically(pil_img, output_path, "JPEG", quality=quality)
    return output_path


# Background pre-renderer
_prerender_executor = ThreadPoolExecutor(max_workers=4)


def _render_one(src_path: str, dst_path: str, max_size: int, quality: int):
    """Worker function for background pre-rendering."""
    try:
        render_image(Path(src_path), Path(dst_path), max_size=max_size, quality=quality)
    except Exception as e:
        print(f"Pre-render failed {src_path}: {e}")


def prerender_all(
    session,
    max_size: int = 800,
    quality: int = 95,
    cancelled: "threading.Event | None" = None,
    on_done=None,
) -> None:
    """
    Kick off background pre-rendering of all images in a session.

    Uses a thread pool with 4 workers. Non-blocking — returns
    immediately. Renders display-size WebP previews (~30-60KB each)
    for instant browsing. On-demand render is the fallback for any
    that aren't ready yet.
    """
    tasks = []
    for cond_name, cond_data in session.conditions.items():
        image_sets = cond_data.get("image_sets", {})
        for base_name, channels in image_sets.items():
            cache_dir = session.get_render_dir(cond_name, base_name)
            for suffix, file_path in channels.items():
                cache_path = cache_dir / f"{suffix}_{max_size}_gray.jpg"
                if not cache_path.exists():
                    tasks.append((str(file_path), str(cache_path)))

    if not tasks:
        if on_done is not None:
            on_done()
        return

    print(f"Pre-rendering {len(tasks)} images in background (4 workers)...")

    # ``on_done`` runs once every job has finished or been skipped, so the
    # caller knows nothing is writing into the folder any more. Jobs not yet
    # started are skipped once ``cancelled`` is set.
    remaining = [len(tasks)]
    remaining_guard = threading.Lock()

    def _finished(n: int = 1):
        with remaining_guard:
            remaining[0] -= n
            last = remaining[0] == 0
        if last and on_done is not None:
            on_done()

    def _job(src, dst):
        try:
            if cancelled is None or not cancelled.is_set():
                # An image opening in the editor goes first: its pyramid is what the person waits for.
                from cellquant.editor.pyramid import wait_foreground_idle
                wait_foreground_idle(60)
                _render_one(src, dst, max_size, quality)
        finally:
            _finished()

    def _run():
        submitted = 0
        try:
            for src, dst in tasks:
                _prerender_executor.submit(_job, src, dst)
                submitted += 1
        finally:
            if submitted < len(tasks):
                _finished(len(tasks) - submitted)

    threading.Thread(target=_run, daemon=True).start()
