"""ImageJ RoiSet.zip written beside a cell mask.

Each cell becomes a *traced* ROI (type 8): the outer boundary of its largest
4-connected component, followed along pixel edges with vertices on integer
pixel corners. Rasterised by the ImageJ rule (a pixel belongs to the polygon
when its centre is inside) a one-component, hole-free cell comes back
pixel for pixel; that is what ``exact`` means. Cells with holes or several
fragments are written as the outer boundary of their largest fragment and are
reported as lossy.

The zip is written with the standard library's ``zipfile``, entries stored
(uncompressed: an ROI is ~150 bytes) into memory and then to the file in one
go. Fiji's ROI Manager reads RoiSets with Java's ``ZipInputStream``, which
reads local headers in order and rejects stored entries that use data
descriptors: ``zipfile`` writing to a seekable buffer puts the sizes and CRC
in every local header and uses no data descriptors; it adds zip64 end
records only above 65535 entries; names are ASCII ``Cell_<id>.roi``.

The RoiSet is never written by a commit. The engine writes it on request
(``POST /editor/{session}/roiset``): the editor asks after an image's save
has settled when the person leaves it (up to :data:`ROISET_AUTO_MAX_CELLS`
cells), at window close, and on demand (Write RoiSet, Open in Fiji).

A sidecar ``<roiset>.index.json`` records the mask fingerprint the RoiSet was
written from, the sha256 of the zip, and per cell the sha1 of its crop, its
bbox, whether it was exact and the digest of the ROI's geometry
(``geom``, :func:`cellquant.core.io.roi_export.geometry_digest`): an import
recognises a ``Cell_<id>`` ROI that comes back from Fiji with that geometry
as unchanged and leaves the cell as it is. A sidecar that cannot be read
(damaged, planted, a link or a folder) is set aside and a fresh one written. A RoiSet is current only when both the mask
fingerprint and the zip's digest match (a zip that Fiji or anyone else saved
over is never taken for ours), and only then are its entries reused.

The Export screen's encoder (``core/io/roi_export.py``) is separate.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import stat
import struct
import threading
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from cellquant.core.io.roi_export import decode_roi_or_reason, geometry_digest, polygon_digest
from cellquant.core.segmentation.mask_utils import cell_bounding_boxes
from cellquant.editor.state import replace_retrying

ROI_TRACED = 8
SUB_PIXEL_RESOLUTION = 128
MAX_SHORT = 32767
ROI_VERSION = 228
INDEX_VERSION = 3
# Sidecars of these versions are read (version 2 has no ``geom``; it is added on the next write).
_INDEX_VERSIONS = (2, 3)
# A sidecar larger than this is not read (500 000 cells take about 90 MB).
MAX_INDEX_BYTES = 256 << 20
# Above this many cells the RoiSet is written only when asked for (Write
# RoiSet, Open in Fiji), never when leaving an image or closing the window.
ROISET_AUTO_MAX_CELLS = 20000
# A previous RoiSet larger than this is not read back for reuse.
MAX_PREVIOUS_ZIP_BYTES = 2 << 30
_HEADER = 64
_HEADER2 = 64
_EIGHT = np.ones((3, 3), dtype=bool)
_FOUR = ndi.generate_binary_structure(2, 1)
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)

# Heading 0..3 = east, south, west, north (image coordinates, y down). The cell is
# kept on the right of the direction of travel. For each heading, the pixels
# ahead of a vertex on the right and on the left, as offsets from the vertex.
_DY = (0, 1, 0, -1)
_DX = (1, 0, -1, 0)
_AHEAD_RIGHT = ((0, 0), (0, -1), (-1, -1), (-1, 0))
_AHEAD_LEFT = ((-1, 0), (0, 0), (0, -1), (-1, -1))

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


@dataclass
class RoisetReport:
    n_cells: int
    lossy_ids: list[int] = field(default_factory=list)
    reused: int = 0
    # False when nothing was written (``max_cells`` was exceeded).
    written: bool = True


def _outer_boundary(comp: np.ndarray) -> list[tuple[int, int]]:
    """Corner vertices ``(x, y)`` of the outer boundary of the 4-connected,
    non-empty ``comp``, in crop coordinates (pixel corners; pixel ``(r, c)``
    spans corners ``c..c+1`` and ``r..r+1``).

    At a vertex where two cells touch only diagonally the walk turns towards
    the cell it arrived along, so diagonal neighbours stay separate (4-connectivity).
    """
    h, w = comp.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = comp
    rows = padded.tolist()
    r, c = divmod(int(comp.ravel().argmax()), w)   # first cell pixel in raster order
    start = (r + 1, c + 1)                         # its top-left corner, padded coordinates
    y, x = start
    d = 0
    verts: list[tuple[int, int]] = []
    while True:
        ar, ac = _AHEAD_RIGHT[d]
        lr, lc = _AHEAD_LEFT[d]
        if not rows[y + ar][x + ac]:
            nd = (d + 1) & 3          # nothing on the right ahead: turn right
        elif rows[y + lr][x + lc]:
            nd = (d + 3) & 3          # cell on both sides ahead: turn left
        else:
            nd = d
        if nd != d:
            verts.append((x - 1, y - 1))
            d = nd
        y += _DY[d]
        x += _DX[d]
        if (y, x) == start:
            verts.append((x - 1, y - 1))   # start is a convex corner: heading N to E
            return verts


def encode_cell_roi(crop: np.ndarray, top: int, left: int, name: str) -> tuple[bytes, bool]:
    """Encode one cell as an ImageJ traced ROI.

    ``crop`` is the cell's boolean mask cropped to its bounding box, whose
    upper-left pixel is at image row ``top``, column ``left``. Returns
    ``(roi_bytes, exact)``; ``exact`` is true when the cell is one 4-connected
    component without holes.
    """
    data, exact, _geom = _encode_cell(crop, top, left, name)
    return data, exact


def _encode_cell(crop: np.ndarray, top: int, left: int, name: str) -> tuple[bytes, bool, str]:
    """:func:`encode_cell_roi` plus the digest of the ROI's geometry (as an
    import computes it from the decoded ROI: its vertices as floats)."""
    crop = np.asarray(crop, dtype=bool)
    labelled, n_comp = ndi.label(crop, structure=_FOUR)
    if n_comp == 0:
        raise ValueError("cannot encode an empty cell")
    if n_comp == 1:
        comp = crop
    else:
        comp = labelled == (int(np.argmax(np.bincount(labelled.ravel())[1:])) + 1)
    exact = n_comp == 1 and not _has_hole(comp)
    verts = [(x + left, y + top) for x, y in _outer_boundary(comp)]
    return _encode_traced(verts, name), exact, polygon_digest(verts)


def _has_hole(comp: np.ndarray) -> bool:
    """Background inside ``comp`` that does not reach the outside even
    diagonally (what the traced outline would swallow)."""
    padded = np.ones((comp.shape[0] + 2, comp.shape[1] + 2), dtype=bool)
    padded[1:-1, 1:-1] = ~comp
    return ndi.label(padded, structure=_EIGHT)[1] > 1


def _encode_traced(verts: list[tuple[int, int]], name: str) -> bytes:
    """A version-228 traced ROI with its name in header2 (see the format notes
    in ``core/io/roi_export.py``). Coordinates above 32767 are written as
    sub-pixel floats (absolute), which ImageJ reads instead of the shorts; more
    than 65535 vertices put the count in the int at 18."""
    n = len(verts)
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    sub_pixel = max(x1, y1) > MAX_SHORT

    header = bytearray(_HEADER)
    header[0:4] = b"Iout"
    struct.pack_into(">h", header, 4, ROI_VERSION)
    header[6] = ROI_TRACED
    struct.pack_into(">HHHH", header, 8, y0 & 0xFFFF, x0 & 0xFFFF, y1 & 0xFFFF, x1 & 0xFFFF)
    if n <= 0xFFFF:
        struct.pack_into(">H", header, 16, n)
    else:
        struct.pack_into(">i", header, 18, n)
    if sub_pixel:
        struct.pack_into(">h", header, 50, SUB_PIXEL_RESOLUTION)

    # Relative shorts (ImageJ reads them with getShort; with sub-pixel
    # resolution it uses the floats instead).
    body = (struct.pack(f">{n}H", *(min(x - x0, 0xFFFF) for x in xs))
            + struct.pack(f">{n}H", *(min(y - y0, 0xFFFF) for y in ys)))
    if sub_pixel:
        body += struct.pack(f">{n}f", *xs) + struct.pack(f">{n}f", *ys)
    header2_at = _HEADER + len(body)
    struct.pack_into(">i", header, 60, header2_at)
    header2 = bytearray(_HEADER2)
    struct.pack_into(">ii", header2, 16, header2_at + _HEADER2, len(name))
    return bytes(header) + body + bytes(header2) + name.encode("utf-16-be")


def index_path(roiset_path: Path) -> Path:
    return roiset_path.with_name(roiset_path.name + ".index.json")


def _plain_file(path: Path) -> Optional[os.stat_result]:
    """``lstat`` of ``path`` if it is a regular file, not a link or junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    reparse = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if stat.S_ISLNK(st.st_mode) or reparse or not stat.S_ISREG(st.st_mode):
        return None
    return st


def _read_plain(path: Path, limit: int) -> Optional[bytes]:
    st = _plain_file(path)
    if st is None or st.st_size > limit:
        return None
    try:
        with open(path, "rb") as f:
            # The size it had (+1 to see growth), never the limit: read(n) reserves n bytes.
            data = f.read(st.st_size + 1)
    except OSError:
        return None
    return data if len(data) == st.st_size else None


def _load_index(roiset_path: Path, set_aside_bad: bool = False) -> dict:
    """The sidecar, or ``{}`` when there is none or it cannot be used.

    Anything at the sidecar's name that is not a readable index (a link, a
    junction, a folder, too large, not JSON, nested too deep, the wrong
    shape) is treated as absent; with ``set_aside_bad`` (a writer, under the
    RoiSet's lock) it is also renamed out of the way, which renames a link
    itself and never follows it, so the fresh sidecar can be written."""
    path = index_path(roiset_path)
    try:
        os.lstat(path)
    except OSError:
        return {}
    index = None
    raw = _read_plain(path, MAX_INDEX_BYTES)
    if raw is not None:
        try:
            index = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError, MemoryError):
            index = None
    del raw
    if not isinstance(index, dict) or not isinstance(index.get("cells", {}), dict):
        if set_aside_bad:
            _set_aside(path)
        return {}
    if index.get("version") not in _INDEX_VERSIONS:
        return {}
    return index


def _set_aside(path: Path) -> None:
    """Rename whatever is at ``path`` (a file, a link, a folder) to
    ``<name>.bad-<hex>`` beside it; rename never follows a link."""
    try:
        os.rename(path, path.with_name(f"{path.name}.bad-{secrets.token_hex(6)}"))
    except OSError:
        pass


def cell_geometries(roiset_path: Path, fingerprint) -> dict[int, str]:
    """``{cell id: geometry digest}`` of the ROIs CellQuant last wrote into
    the RoiSet at ``roiset_path``, from its sidecar, only when that write was
    made from the mask as it is now (the sidecar recorded this
    ``fingerprint``). ``{}`` when there is no usable sidecar or it describes
    another mask: after a re-segmentation the same ``Cell_<id>`` names other
    cells, so an old ROI must never be taken for an unchanged current cell.
    Read only."""
    index = _load_index(Path(roiset_path))
    if not index or index.get("fingerprint") != fingerprint:
        return {}
    cells = index.get("cells", {})
    out: dict[int, str] = {}
    for key, entry in cells.items():
        if isinstance(entry, dict) and isinstance(entry.get("geom"), str) and str(key).isdigit():
            out[int(key)] = entry["geom"]
    return out


def sidecar_state(roiset_path: Path, fingerprint, zip_sha256: str) -> str:
    """What the image's RoiSet sidecar says about an ROI file being imported.

    ``"current"``: the sidecar describes the mask as it is now, so a
    ``Cell_<id>`` ROI drawn differently from what CellQuant wrote was changed
    after CellQuant wrote it. ``"earlier"``: the file is the very RoiSet
    CellQuant wrote (its sha256 is the sidecar's) but from an earlier version
    of the mask. ``"unknown"``: no usable sidecar, or the file is not the one
    it describes. Read only."""
    index = _load_index(Path(roiset_path))
    if not index:
        return "unknown"
    if index.get("fingerprint") == fingerprint:
        return "current"
    if index.get("zip_sha256") == zip_sha256:
        return "earlier"
    return "unknown"


_TEMP_NAME = r"(\.index\.json)?\.tmp-\d+-[0-9a-f]{16}"
# Temp files older than this are left over from a write that was cut off.
STALE_TEMP_SECONDS = 60.0


def sweep_temp_files(roiset_path: Path, now: Optional[float] = None) -> int:
    """Delete what an interrupted write of this RoiSet left beside it: only
    files named as :func:`_write_exclusive_then_replace` names them
    (``<roiset>.tmp-<pid>-<16 hex>``, ``<roiset>.index.json.tmp-...``), that are
    plain files (never a link or junction, never followed) and older than
    :data:`STALE_TEMP_SECONDS`. Returns how many were deleted."""
    import re
    import time

    roiset_path = Path(roiset_path)
    pattern = re.compile(re.escape(roiset_path.name) + _TEMP_NAME)
    now = time.time() if now is None else now
    deleted = 0
    try:
        names = os.listdir(roiset_path.parent)
    except OSError:
        return 0
    for name in names:
        if not pattern.fullmatch(name):
            continue
        st = _plain_file(roiset_path.parent / name)
        if st is None or now - st.st_mtime < STALE_TEMP_SECONDS:
            continue
        try:
            os.unlink(roiset_path.parent / name)
            deleted += 1
        except OSError:
            pass
    return deleted


def _current_zip(roiset_path: Path, index: dict) -> Optional[bytes]:
    """The RoiSet's bytes, if it is the zip the index describes (same sha256)."""
    want = index.get("zip_sha256")
    if not isinstance(want, str):
        return None
    # No more than the zip the index describes can take (its entries, their
    # headers and names): a planted huge file is never read.
    cells = index.get("cells") if isinstance(index.get("cells"), dict) else {}
    expected = sum(c["len"] + 256 for c in cells.values()
                   if isinstance(c, dict) and isinstance(c.get("len"), int) and 0 < c["len"] < (1 << 26))
    data = _read_plain(roiset_path, min(MAX_PREVIOUS_ZIP_BYTES, expected + (1 << 20)))
    if data is None or hashlib.sha256(data).hexdigest() != want:
        return None
    return data


def previous_report(roiset_path: Path, fingerprint) -> Optional[RoisetReport]:
    """The report of the last write when the RoiSet is current: its sidecar
    recorded this ``fingerprint`` of the mask and the zip on disk is the one
    that write made. Else ``None``."""
    roiset_path = Path(roiset_path)
    if fingerprint is None:
        return None
    index = _load_index(roiset_path)
    rep = index.get("report")
    if index.get("fingerprint") != fingerprint or not isinstance(rep, dict):
        return None
    if _current_zip(roiset_path, index) is None:
        return None
    try:
        return RoisetReport(int(rep["n_cells"]), [int(i) for i in rep["lossy_ids"]], int(rep["reused"]))
    except (KeyError, TypeError, ValueError):
        return None


def _crop_digest(crop: np.ndarray) -> str:
    h = hashlib.sha1(struct.pack(">II", *crop.shape))
    h.update(np.packbits(crop).tobytes())
    return h.hexdigest()


def _slice(old_zip: bytes, prev: dict) -> Optional[bytes]:
    """A cell's entry in the previous zip, where the index says it is, if its CRC matches."""
    at, n, crc = prev.get("at"), prev.get("len"), prev.get("crc")
    if not (isinstance(at, int) and isinstance(n, int) and isinstance(crc, int)) or at < 0 or n < 64:
        return None
    data = old_zip[at:at + n]
    if len(data) != n or data[:4] != b"Iout" or zlib.crc32(data) != crc:
        return None
    return data


def _lock_for(roiset_path: Path) -> threading.Lock:
    key = str(roiset_path).lower()
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def write_roiset(mask_path: Path, roiset_path: Path, *, fingerprint=None,
                 labels: Optional[np.ndarray] = None,
                 max_cells: Optional[int] = None) -> RoisetReport:
    """Write ``roiset_path`` (a zip of ``Cell_<id>.roi``) for the label mask in
    ``mask_path`` (``.npy``), or for ``labels`` when given (already read).

    Incremental: a cell whose crop and bbox are unchanged since the last
    write reuses its entry from the previous zip, provided that zip is the
    one the sidecar describes. ``fingerprint`` (any JSON value, from the
    caller: the mask's) is stored so :func:`previous_report` can skip an
    unchanged mask. With ``max_cells``, a mask with more cells writes nothing
    and returns ``written=False``. The zip and the sidecar are each written to
    a new, exclusively created temp file and moved into place; the sidecar is
    removed first and written last, so no crash leaves a sidecar that
    describes another zip (and the digest catches any that does).
    """
    mask_path, roiset_path = Path(mask_path), Path(roiset_path)
    if labels is None:
        labels = np.load(mask_path, allow_pickle=False)
    if labels.ndim != 2:
        raise ValueError("mask must be 2-D")
    if labels.dtype.kind not in "iu":
        raise ValueError("mask must hold integer labels")

    boxes = cell_bounding_boxes(labels)       # one pass; memory never follows the label values
    if max_cells is not None and len(boxes) > max_cells:
        return RoisetReport(n_cells=len(boxes), written=False)

    with _lock_for(roiset_path):
        index = _load_index(roiset_path, set_aside_bad=True)
        old_cells = index.get("cells") if isinstance(index.get("cells"), dict) else {}
        # Entries are reused only from the very zip the index describes (its
        # sha256 is checked), at the offsets the index recorded, CRC-checked.
        old_zip = _current_zip(roiset_path, index) if old_cells else None

        cells: dict[str, dict] = {}
        lossy: list[int] = []
        reused = 0
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for cid, sl in boxes:
                crop = labels[sl] == cid
                top, left = sl[0].start, sl[1].start
                digest = _crop_digest(crop)
                bbox = [top, left, sl[0].stop, sl[1].stop]
                prev = old_cells.get(str(cid))
                data = None
                if old_zip is not None and isinstance(prev, dict) and prev.get("sha1") == digest \
                        and prev.get("bbox") == bbox:
                    data = _slice(old_zip, prev)
                if data is not None:
                    exact = bool(prev.get("exact"))
                    geom = prev.get("geom")
                    if not isinstance(geom, str):          # a version-2 sidecar: computed once
                        geom = geometry_digest(decode_roi_or_reason(data))
                    reused += 1
                else:
                    data, exact, geom = _encode_cell(crop, top, left, f"Cell_{cid}")
                name = f"Cell_{cid}.roi"
                info = zipfile.ZipInfo(name, _ZIP_DATE)
                info.compress_type = zipfile.ZIP_STORED
                zf.writestr(info, data)
                # Stored, no extra field: the data follows the 30-byte local header and the name.
                at = info.header_offset + 30 + len(name)
                cells[str(cid)] = {"sha1": digest, "bbox": bbox, "exact": exact,
                                   "at": at, "len": len(data), "crc": info.CRC, "geom": geom}
                if not exact:
                    lossy.append(cid)
        payload = buf.getbuffer()

        report = RoisetReport(n_cells=len(cells), lossy_ids=lossy, reused=reused)
        roiset_path.parent.mkdir(parents=True, exist_ok=True)
        index_path(roiset_path).unlink(missing_ok=True)
        _write_exclusive_then_replace(roiset_path, payload)
        _write_exclusive_then_replace(index_path(roiset_path), json.dumps({
            "version": INDEX_VERSION, "fingerprint": fingerprint,
            "zip_sha256": hashlib.sha256(payload).hexdigest(),
            "report": asdict(report), "cells": cells}, separators=(",", ":")).encode("utf-8"))
        return report


def _write_exclusive_then_replace(path: Path, data) -> None:
    """Write ``data`` to a new temp file beside ``path`` under an unpredictable
    name, created exclusively (nothing planted there is written through),
    then move it over ``path`` (which replaces a link at ``path`` itself,
    never what it points to)."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        replace_retrying(tmp, path, timeout=1.0)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def retire_for_mask(mask_path: Path) -> Optional[Path]:
    """The mask at ``mask_path`` was just replaced by something other than the
    editor's commit (a re-segmentation, a video ROI pass, a hand edit made
    outside the editor): the RoiSet beside it describes cells that no longer
    exist, so it must never be opened or imported as current.

    The sidecar is removed. The zip is removed when it is the very file
    CellQuant wrote (its sha256 is the sidecar's: nothing of the person's is
    in it); any other file at that name (saved over in Fiji, a link, a
    folder) is renamed to ``<name>.outdated-<hex>`` beside it, which is not a
    ``.zip`` (the import refuses it) and never follows a link. Returns where
    it was set aside, or None. Called under the mask's write lock."""
    roiset_path = roiset_path_for(Path(mask_path))
    idx = index_path(roiset_path)
    with _lock_for(roiset_path):
        index = _load_index(roiset_path)
        ours = bool(index) and _current_zip(roiset_path, index) is not None
        if _plain_file(idx) is not None:
            idx.unlink(missing_ok=True)
        else:
            _set_aside(idx)
        try:
            os.lstat(roiset_path)
        except OSError:
            return None
        if ours and _plain_file(roiset_path) is not None:
            roiset_path.unlink(missing_ok=True)
            return None
        aside = roiset_path.with_name(f"{roiset_path.name}.outdated-{secrets.token_hex(6)}")
        try:
            os.rename(roiset_path, aside)
        except OSError:
            return None
        return aside


def roiset_path_for(mask_path: Path) -> Path:
    """``<base>_RoiSet.zip`` beside ``<base>_masks.npy`` (as ``prepare`` reports it)."""
    from cellquant.editor.sources import _roiset_path
    return _roiset_path(Path(mask_path))


def write_for_session(session, condition: str, base_name: str, kind: str,
                      auto: bool = False) -> tuple[RoisetReport, Path]:
    """Write the RoiSet of one image's committed mask, unless the one on disk
    is current (then its report is returned and nothing is written).

    The mask is read under the commit lock (a save waits for the read, never
    fails because of it) and the RoiSet is written after the lock is let go.
    ``auto``: the editor asked on its own (leaving an image, closing): above
    :data:`ROISET_AUTO_MAX_CELLS` cells nothing is written.
    """
    from fastapi import HTTPException

    from cellquant.editor import commit, ops

    if kind == "tracked":
        raise HTTPException(400, commit.TRACKED_VIEW_ONLY)
    target = commit.target_path(session, condition, base_name, kind)
    roiset = roiset_path_for(target)
    current = commit.fingerprint(target)
    if current is not None:
        prev = previous_report(roiset, current.model_dump())
        if prev is not None:
            return prev, roiset
    labels, current = ops.read_committed(session, condition, base_name, kind, None)
    try:
        report = write_roiset(target, roiset, fingerprint=current.model_dump(), labels=labels,
                              max_cells=ROISET_AUTO_MAX_CELLS if auto else None)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return report, roiset
