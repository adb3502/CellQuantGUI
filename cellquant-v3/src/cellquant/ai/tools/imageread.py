"""Bounded reads of a dataset image for the assistant (previews, intensity statistics).

The engine also runs GPU jobs for every open window, so the assistant never
materialises a full-resolution plane. ``read_decimated`` returns every
``step``-th pixel in each direction, at most ``max_edge`` on the long side:

* uncompressed TIFF pages are memory-mapped and sliced;
* compressed TIFF pages are read strip by strip (or tile by tile) through
  ``tifffile``'s zarr view, one chunk in memory at a time;
* anything else (PNG, JPEG, odd TIFF layouts) is decoded whole only below
  ``MAX_DECODE_BYTES``; above it the image is refused (``ImageTooLarge``).

Memory: the slice itself (at most ``max_edge``² samples) plus one chunk;
well under 64 MB for the defaults, whatever the source size (tested).

``open_inside`` opens a file and then checks where the *opened handle*
really points, so a folder swapped for a junction between check and read
cannot redirect it; every read then goes through that handle.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

MAX_READ_EDGE = 2048
MAX_DECODE_BYTES = 256 * 1024 * 1024


class ImageTooLarge(Exception):
    """The image cannot be read within the memory limit."""


class OutsideDataset(Exception):
    """The opened file is not inside the folder it must be in."""


# ── Opening ────────────────────────────────────────────────────────


def _final_path_of(fh) -> str:
    """The real path of an open file (after junctions, symlinks, 8.3 names)."""
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD,
                                                 wintypes.DWORD]
        k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        handle = msvcrt.get_osfhandle(fh.fileno())
        buf = ctypes.create_unicode_buffer(32768)
        n = k32.GetFinalPathNameByHandleW(handle, buf, len(buf), 0)
        if not n or n >= len(buf):
            raise OSError("could not resolve the opened file")
        path = buf.value
        if path.startswith("\\\\?\\UNC\\"):
            return "\\\\" + path[8:]
        return path[4:] if path.startswith("\\\\?\\") else path
    return os.path.realpath(f"/proc/self/fd/{fh.fileno()}")  # pragma: no cover


def open_inside(path: Path, root: Path):
    """``path`` opened for reading, if the opened file lies inside ``root``."""
    fh = open(path, "rb")
    try:
        real = Path(os.path.normcase(_final_path_of(fh)))
        base = Path(os.path.normcase(os.path.realpath(root)))
        if not (real == base or base in real.parents):
            raise OutsideDataset(str(path))
        return fh
    except BaseException:
        fh.close()
        raise


# ── Reading ────────────────────────────────────────────────────────


def step_for(height: int, width: int, max_edge: int = MAX_READ_EDGE) -> int:
    return max(1, math.ceil(max(height, width) / max_edge))


def _to_2d(a: np.ndarray) -> np.ndarray:
    if a.ndim == 3 and a.shape[-1] in (3, 4):  # RGB(A): luminance of the colour samples
        return a[..., :3].astype(np.float32).mean(axis=-1)
    if a.ndim != 2:
        raise ImageTooLarge("not a single 2-D plane")
    return a


def _tiff_decimated(fh, max_edge: int) -> tuple[np.ndarray, tuple[int, int]]:
    import tifffile

    with tifffile.TiffFile(fh) as tif:
        page = tif.pages[0]
        shape = tuple(page.shape)
        if len(shape) not in (2, 3) or (len(shape) == 3 and shape[-1] not in (3, 4)):
            raise ImageTooLarge("not a single 2-D plane")
        h, w = shape[0], shape[1]
        s = step_for(h, w, max_edge)
        if page.is_memmappable:
            dtype = np.dtype(tif.byteorder + page.dtype.char)
            full = np.memmap(fh, dtype=dtype, mode="r", offset=page.dataoffsets[0], shape=shape)
            part = np.array(full[::s, ::s])
            del full
        else:
            try:
                import zarr

                part = np.asarray(zarr.open(page.aszarr(), mode="r")[::s, ::s])
            except Exception:
                if h * w * page.dtype.itemsize * (shape[2] if len(shape) == 3 else 1) > MAX_DECODE_BYTES:
                    raise ImageTooLarge("too large to read") from None
                part = np.array(page.asarray()[::s, ::s])
        return _to_2d(part), (h, w)


def _pil_decimated(fh, max_edge: int) -> tuple[np.ndarray, tuple[int, int]]:
    from PIL import Image

    with Image.open(fh) as im:
        w, h = im.size
        bands = len(im.getbands())
        if w * h * max(bands, 2) > MAX_DECODE_BYTES:
            raise ImageTooLarge("too large to read")
        s = step_for(h, w, max_edge)
        if s > 1:
            im.draft(im.mode, (max(1, w // s), max(1, h // s)))  # JPEG: decode at a reduced size
            im = im.reduce(max(1, round(im.size[0] / max(1, w // s))))
        return _to_2d(np.asarray(im)), (h, w)


def read_decimated(fh, max_edge: int = MAX_READ_EDGE) -> tuple[np.ndarray, tuple[int, int]]:
    """``(every step-th pixel, (source height, source width))`` of the first plane."""
    head = fh.read(4)
    fh.seek(0)
    if head[:2] in (b"II", b"MM"):
        return _tiff_decimated(fh, max_edge)
    return _pil_decimated(fh, max_edge)


def read_mask_decimated(fh, source_shape: tuple[int, int], step: int) -> np.ndarray | None:
    """The saved label mask, memory-mapped and sliced like the image; None if it does not match."""
    fmt = np.lib.format
    try:
        version = fmt.read_magic(fh)
        reader = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = reader(fh)
    except Exception:
        return None
    if tuple(shape) != tuple(source_shape) or fortran or dtype.hasobject:
        return None
    full = np.memmap(fh, dtype=dtype, mode="r", offset=fh.tell(), shape=tuple(shape))
    part = np.array(full[::step, ::step])
    del full
    return part
