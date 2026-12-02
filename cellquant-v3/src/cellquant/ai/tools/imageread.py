"""Bounded reads of a dataset image for the assistant (previews, intensity statistics).

The engine also runs GPU jobs for every open window, so the assistant never
materialises a full-resolution plane. ``read_analysed_plane`` returns every
``step``-th pixel in each direction (at most ``max_edge`` on the long side) of
**the plane the analysis measures**: the plane ``core.io.image_loader.load_image``
returns for that file (see ``analysed_plane``).

How the pixels are read, with nothing but ``tifffile`` (the engine bundle has
no ``zarr``):

* an uncompressed, contiguous TIFF page is memory-mapped and sliced;
* any other TIFF page is read **segment by segment** (strip or tile): each
  segment's raw bytes are read, decoded with ``tifffile``'s own decoder, the
  wanted rows and columns are copied out, and the segment is dropped. Before
  anything is decoded, the size of the largest decoded segment is computed
  from the tags; above ``MAX_DECODE_BYTES`` the image is refused
  (``ImageTooLarge``), so one huge compressed strip is never decoded;
  segments with no wanted row are not even read;
* other formats (PNG, JPEG, ...) are decoded whole by PIL only when the
  decoded image (after JPEG's reduced-size decoding) is at most
  ``MAX_DECODE_BYTES``.

Peak memory: the decimated result plus about three segments (raw bytes, the
decoded segment, decoder scratch): under 64 MB for ``MAX_DECODE_BYTES`` =
16 MB (tests measure it with ``zarr`` unimportable).

``open_inside`` opens a file and then checks where the *opened handle*
really points, so a folder swapped for a junction between check and read
cannot redirect it; every read then goes through that handle.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_READ_EDGE = 2048
MAX_DECODE_BYTES = 16 * 1024 * 1024  # the largest piece of an image decoded at once


class ImageTooLarge(Exception):
    """The image cannot be read within the memory limit."""


class NotOnePlane(ImageTooLarge):
    """The file is not something the analysis reads as one plane (a time-lapse,
    more than three dimensions, an unusual layout)."""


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


# ── Which plane ────────────────────────────────────────────────────


def step_for(height: int, width: int, max_edge: int = MAX_READ_EDGE) -> int:
    return max(1, math.ceil(max(height, width) / max_edge))


@dataclass(frozen=True)
class Pick:
    """``load_image``'s choice for a 3-D array: index ``index`` along ``axis``."""

    axis: int
    index: int


def load_image_pick(shape: tuple[int, ...]) -> Pick | None:
    """The 2-D plane ``load_image`` takes from an array of ``shape`` as the
    reader returns it (``None`` for 2-D). Mirrors, in order:

    1. ``skimage.io.imread`` moving a leading axis of 3 or 4 to the end when
       the last axis is not 3 or 4;
    2. ``load_image``: a first axis of at most 5 is a channel axis (first
       entry), else a last axis of at most 5 (first entry), else the middle
       slice of the first axis.
    """
    if len(shape) == 2:
        return None
    if len(shape) != 3:
        raise NotOnePlane("several channels, slices or positions in one file: not one plane")
    swapped = shape[-1] not in (3, 4) and shape[0] in (3, 4)
    eff = (shape[1], shape[2], shape[0]) if swapped else shape
    to_orig = (1, 2, 0) if swapped else (0, 1, 2)  # effective axis -> axis of ``shape``
    if 0 < eff[0] <= 5:
        axis, index = 0, 0
    elif 0 < eff[-1] <= 5:
        axis, index = 2, 0
    else:
        axis, index = 0, eff[0] // 2
    pick = Pick(to_orig[axis], index)
    if pick.axis == 1:  # only for an image a few pixels tall
        raise NotOnePlane("unusual image layout")
    return pick


def _kind(axes: str, axis: int) -> str:
    letter = axes[axis].upper() if axes and axis < len(axes) else ""
    if letter == "Z":
        return "z_slice"
    if letter in ("C", "S"):
        return "channel"
    return "slice"


# ── Reading a TIFF ─────────────────────────────────────────────────


def _page_layout(page) -> tuple[int, int, int, bool]:
    """``(height, width, samples, planar)`` of one page."""
    spp = int(getattr(page, "samplesperpixel", 1) or 1)
    planar = spp > 1 and int(getattr(page, "planarconfig", 1)) == 2
    return int(page.imagelength), int(page.imagewidth), spp, planar


def _segment_bytes(page, h: int, w: int, spp: int, planar: bool) -> int:
    contig = 1 if planar else spp
    itemsize = np.dtype(page.dtype).itemsize
    if page.is_tiled:
        return int(page.tilelength) * int(page.tilewidth) * int(getattr(page, "tiledepth", 1) or 1) * contig * itemsize
    rows = min(int(page.rowsperstrip or h), h)
    return rows * w * contig * itemsize


def _first_multiple(start: int, s: int) -> int:
    return -(-start // s) * s


def _read_segments(fh, page, sample: int, s: int) -> np.ndarray:
    h, w, spp, planar = _page_layout(page)
    if _segment_bytes(page, h, w, spp, planar) > MAX_DECODE_BYTES:
        raise ImageTooLarge("image too large to preview: it is stored in pieces too large to decode")
    offsets, counts = page.dataoffsets, page.databytecounts
    if counts and max(counts) > MAX_DECODE_BYTES:
        raise ImageTooLarge("image too large to preview: it is stored in pieces too large to read")
    per_plane = len(offsets) // spp if planar else len(offsets)
    first = sample * per_plane if planar else 0
    out = np.zeros((-(-h // s), -(-w // s)), dtype=page.dtype)
    if page.is_tiled:
        tl, tw = int(page.tilelength), int(page.tilewidth)
        across = -(-w // tw)
    else:
        tl, tw, across = min(int(page.rowsperstrip or h), h), w, 1
    decode = page.decode
    jpegtables = getattr(page, "jpegtables", None)
    for j in range(first, first + per_plane):
        k = j - first
        y0, x0 = (k // across) * tl, (k % across) * tw
        r0, c0 = _first_multiple(y0, s), _first_multiple(x0, s)
        if r0 >= min(h, y0 + tl) or c0 >= min(w, x0 + tw):
            continue  # no wanted row or column in this segment: not read at all
        if not counts[j]:
            continue  # an empty segment reads as zeros
        fh.seek(offsets[j])
        raw = fh.read(counts[j])
        seg, idx, _ = decode(raw, j, jpegtables=jpegtables)
        del raw
        if seg is None:
            continue
        seg = seg[0, :, :, 0 if planar else sample]
        y0, x0 = int(idx[2]), int(idx[3])
        rows, cols = min(h, y0 + seg.shape[0]) - y0, min(w, x0 + seg.shape[1]) - x0
        r0, c0 = _first_multiple(y0, s), _first_multiple(x0, s)
        part = seg[r0 - y0:rows:s, c0 - x0:cols:s]
        out[r0 // s:r0 // s + part.shape[0], c0 // s:c0 // s + part.shape[1]] = part
        del seg, part
    return out


def _read_page(fh, tif, page, sample: int, s: int) -> np.ndarray:
    h, w, spp, planar = _page_layout(page)
    if page.is_memmappable:
        dtype = np.dtype(tif.byteorder + np.dtype(page.dtype).char)
        full = np.memmap(fh, dtype=dtype, mode="r", offset=page.dataoffsets[0], shape=tuple(page.shape))
        try:
            if spp == 1:
                return np.array(full.reshape(h, w)[::s, ::s])
            if planar:
                return np.array(full[sample, ::s, ::s])
            return np.array(full[::s, ::s, sample])
        finally:
            del full
    return _read_segments(fh, page, sample, s)


def _classify(tif, series) -> str:
    """``DataType`` value of the file, as ``probe_file`` (and so ``load_image``) decides it."""
    from cellquant.core.io.data_type import classify_axes

    shape = tuple(series.shape)
    n_pages = len(tif.pages)
    n_frames = shape[0] if len(shape) >= 3 else 1
    if n_pages > 1 and n_frames == 1:
        n_frames = n_pages
    return classify_axes(getattr(series, "axes", None), max(n_pages, int(n_frames))).value


def _tiff_plane(fh, max_edge: int) -> tuple[np.ndarray, tuple[int, int], dict]:
    import tifffile

    with tifffile.TiffFile(fh) as tif:
        series = tif.series[0]
        shape = tuple(int(n) for n in series.shape)
        axes = str(getattr(series, "axes", "") or "")
        pick = load_image_pick(shape)
        if pick is None:
            page, sample, plane = tif.pages[0], 0, {"kind": "single"}
            spatial = shape
        else:
            if _classify(tif, series) == "timelapse":
                raise NotOnePlane(f"a {shape[0]}-frame time-lapse, which the image analysis does not read "
                                  "as one image (Video Analytics does)")
            plane = {"kind": _kind(axes, pick.axis), "index": pick.index, "of": shape[pick.axis]}
            spatial = tuple(n for i, n in enumerate(shape) if i != pick.axis)
            first = tif.pages[0]
            first_shape = tuple(first.shape)
            if pick.axis == 0 and len(tif.pages) == shape[0] and first_shape == spatial:
                page, sample = tif.pages[pick.index], 0  # one page per slice or channel
            elif len(tif.pages) == 1 and first_shape == shape:
                page, sample = first, pick.index  # samples of one page (RGB, planar channels)
            else:
                raise NotOnePlane("unusual image layout")
        h, w = int(spatial[0]), int(spatial[1])
        s = step_for(h, w, max_edge)
        return _read_page(fh, tif, page, sample, s), (h, w), plane


# ── Reading anything else ──────────────────────────────────────────


def _pil_plane(fh, max_edge: int) -> tuple[np.ndarray, tuple[int, int], dict]:
    from PIL import Image

    with Image.open(fh) as im:
        w, h = im.size
        s = step_for(h, w, max_edge)
        if s > 1:
            im.draft(im.mode, (max(1, w // s), max(1, h // s)))  # JPEG: decode at a reduced size
        bands = len(im.getbands())
        per_sample = {"I;16": 2, "I;16B": 2, "I;16L": 2, "I": 4, "F": 4}.get(im.mode, 1)
        if im.size[0] * im.size[1] * max(bands, 1) * per_sample > MAX_DECODE_BYTES:
            raise ImageTooLarge("image too large to preview")
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        arr = np.asarray(im)
    plane: dict = {"kind": "single"}
    if arr.ndim == 3:  # load_image keeps the first sample of a colour image
        plane = {"kind": "channel", "index": 0, "of": int(arr.shape[2])}
        arr = arr[:, :, 0]
    # On the source's grid (masks are sliced the same way), unless JPEG already decoded smaller.
    k = s if arr.shape == (h, w) else step_for(*arr.shape, max_edge)
    return np.ascontiguousarray(arr[::k, ::k]), (h, w), plane


def read_analysed_plane(fh, max_edge: int = MAX_READ_EDGE) -> tuple[np.ndarray, tuple[int, int], dict]:
    """``(every step-th pixel, (source height, source width), plane)`` of the
    plane ``load_image`` would return for this file. ``plane`` says which:
    ``{"kind": "single"}`` or ``{"kind": "z_slice" | "channel" | "slice",
    "index": i, "of": n}``. Raises ``ImageTooLarge`` (or its subclass
    ``NotOnePlane``) instead of reading beyond the memory limit."""
    head = fh.read(4)
    fh.seek(0)
    if head[:2] in (b"II", b"MM"):
        return _tiff_plane(fh, max_edge)
    return _pil_plane(fh, max_edge)


def read_decimated(fh, max_edge: int = MAX_READ_EDGE) -> tuple[np.ndarray, tuple[int, int]]:
    """``read_analysed_plane`` without the plane description."""
    img, shape, _ = read_analysed_plane(fh, max_edge)
    return img, shape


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
