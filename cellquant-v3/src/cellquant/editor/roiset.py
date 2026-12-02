"""ImageJ RoiSet.zip written beside a cell mask.

Each cell becomes a *traced* ROI (type 8): the outer boundary of its largest
4-connected component, followed along pixel edges with vertices on integer
pixel corners. Rasterised by the ImageJ rule (a pixel belongs to the polygon
when its centre is inside) a one-component, hole-free cell comes back
pixel for pixel; that is what ``exact`` means. Cells with holes or several
fragments are written as the outer boundary of their largest fragment and are
reported as lossy.

The Export screen's encoder (``core/io/roi_export.py``) is separate and
unchanged.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import struct
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from cellquant.editor.state import replace_retrying

ROI_TRACED = 8
SUB_PIXEL_RESOLUTION = 128
MAX_SHORT = 32767
INDEX_VERSION = 1
_HEADER = 64
_HEADER2 = 64
_EIGHT = np.ones((3, 3), dtype=bool)

# Heading 0..3 = east, south, west, north (image coordinates, y down). The cell is
# kept on the right of the direction of travel. For each heading, the pixels
# ahead of a vertex on the right and on the left, as offsets from the vertex.
_DY = (0, 1, 0, -1)
_DX = (1, 0, -1, 0)
_AHEAD_RIGHT = ((0, 0), (0, -1), (-1, -1), (-1, 0))
_AHEAD_LEFT = ((-1, 0), (0, 0), (0, -1), (-1, -1))


@dataclass
class RoisetReport:
    n_cells: int
    lossy_ids: list[int] = field(default_factory=list)
    reused: int = 0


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
    crop = np.asarray(crop, dtype=bool)
    labelled, n_comp = ndi.label(crop)
    if n_comp == 0:
        raise ValueError("cannot encode an empty cell")
    if n_comp == 1:
        comp = crop
    else:
        comp = labelled == (int(np.argmax(np.bincount(labelled.ravel())[1:])) + 1)
    exact = n_comp == 1 and int(ndi.binary_fill_holes(comp, structure=_EIGHT).sum()) == int(comp.sum())

    verts = np.array(_outer_boundary(comp), dtype=np.int64) + np.array([left, top], dtype=np.int64)
    return _encode_traced(verts, name), exact


def _encode_traced(verts: np.ndarray, name: str) -> bytes:
    n = len(verts)
    x0, y0 = int(verts[:, 0].min()), int(verts[:, 1].min())
    x1, y1 = int(verts[:, 0].max()), int(verts[:, 1].max())
    rel = verts - np.array([x0, y0])
    sub_pixel = int(verts.max()) > MAX_SHORT

    header = bytearray(_HEADER)
    header[0:4] = b"Iout"
    struct.pack_into(">h", header, 4, 228 if sub_pixel else 227)
    header[6] = ROI_TRACED
    struct.pack_into(">HHHH", header, 8, y0 & 0xFFFF, x0 & 0xFFFF, y1 & 0xFFFF, x1 & 0xFFFF)
    struct.pack_into(">H", header, 16, n)
    if sub_pixel:
        struct.pack_into(">h", header, 50, SUB_PIXEL_RESOLUTION)

    body = bytearray()
    ints = np.clip(rel, 0, 0xFFFF)
    body += ints[:, 0].astype(">u2").tobytes() + ints[:, 1].astype(">u2").tobytes()
    if not sub_pixel:
        return bytes(header + body)

    body += verts[:, 0].astype(">f4").tobytes() + verts[:, 1].astype(">f4").tobytes()
    header2_at = _HEADER + len(body)
    struct.pack_into(">i", header, 60, header2_at)
    header2 = bytearray(_HEADER2)
    struct.pack_into(">ii", header2, 16, header2_at + _HEADER2, len(name))
    return bytes(header + body + header2 + name.encode("utf-16-be"))


def index_path(roiset_path: Path) -> Path:
    return roiset_path.with_name(roiset_path.name + ".index.json")


def _load_index(roiset_path: Path) -> dict:
    try:
        raw = json.loads(index_path(roiset_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != INDEX_VERSION:
        return {}
    return raw


def previous_report(roiset_path: Path, fingerprint) -> Optional[RoisetReport]:
    """The report of the last write when its sidecar recorded this
    ``fingerprint`` of the mask and the zip is still there, else ``None``."""
    roiset_path = Path(roiset_path)
    index = _load_index(roiset_path)
    rep = index.get("report")
    if fingerprint is None or index.get("fingerprint") != fingerprint or not rep:
        return None
    if not roiset_path.is_file():
        return None
    try:
        return RoisetReport(int(rep["n_cells"]), [int(i) for i in rep["lossy_ids"]], int(rep["reused"]))
    except (KeyError, TypeError, ValueError):
        return None


class _StoredZipWriter:
    """Minimal streaming writer for a zip of stored (uncompressed) entries.

    ROI entries are ~100 bytes, so compression buys nothing, and
    ``zipfile.ZipFile`` spends most of its time seeking back to patch headers
    (about 30 s per 100 000 entries here). Sizes and CRCs are known up front,
    so each entry is written once. Local headers carry the sizes (no data
    descriptors: ImageJ reads zips with Java's ``ZipInputStream``, which
    rejects stored entries that use them). Zip64 end records are added from
    65535 entries on. Timestamps are fixed, so equal cells give equal bytes.
    """

    _DOS_DATE = (1 << 5) | 1            # 1980-01-01

    def __init__(self, out):
        self._out = out
        self._offset = 0
        self._central: list[bytes] = []

    def write(self, name: str, data: bytes) -> None:
        raw_name = name.encode("utf-8")
        crc = zlib.crc32(data)
        flags = 0x800 if len(raw_name) != len(name) else 0
        head = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, flags, 0, 0, self._DOS_DATE,
                           crc, len(data), len(data), len(raw_name), 0)
        self._central.append(struct.pack(
            "<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, flags, 0, 0, self._DOS_DATE, crc,
            len(data), len(data), len(raw_name), 0, 0, 0, 0, 0, self._offset) + raw_name)
        self._out.write(head)
        self._out.write(raw_name)
        self._out.write(data)
        self._offset += len(head) + len(raw_name) + len(data)
        if self._offset >= 0xFFFFFFFF:
            raise ValueError("RoiSet would exceed 4 GiB")

    def close(self) -> None:
        directory = b"".join(self._central)
        n = len(self._central)
        tail = b""
        if n >= 0xFFFF:
            at = self._offset + len(directory)
            tail = struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, 45, 45, 0, 0, n, n,
                               len(directory), self._offset)
            tail += struct.pack("<IIQI", 0x07064B50, 0, at, 1)
        eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, min(n, 0xFFFF), min(n, 0xFFFF),
                           len(directory), self._offset, 0)
        self._out.write(directory)
        self._out.write(tail)
        self._out.write(eocd)


class _PreviousZip:
    """Entries of the previous RoiSet, served from one in-memory copy of the
    file (no handle stays open, so the file can be replaced afterwards).
    Anything unreadable, compressed or failing its CRC is simply absent."""

    def __init__(self, path: Optional[Path]):
        self._buf = b""
        self._infos: dict[str, zipfile.ZipInfo] = {}
        if path is None:
            return
        try:
            self._buf = path.read_bytes()
            with zipfile.ZipFile(io.BytesIO(self._buf)) as zf:
                self._infos = {i.filename: i for i in zf.infolist()
                               if i.compress_type == zipfile.ZIP_STORED}
        except (OSError, zipfile.BadZipFile):
            self._buf, self._infos = b"", {}

    def get(self, name: str) -> Optional[bytes]:
        info = self._infos.get(name)
        if info is None:
            return None
        at = info.header_offset
        if self._buf[at:at + 4] != b"PK\x03\x04":
            return None
        name_len, extra_len = struct.unpack_from("<HH", self._buf, at + 26)
        start = at + 30 + name_len + extra_len
        data = self._buf[start:start + info.file_size]
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            return None
        return data


def _crop_digest(crop: np.ndarray) -> str:
    h = hashlib.sha1(struct.pack(">II", *crop.shape))
    h.update(np.packbits(crop).tobytes())
    return h.hexdigest()


def write_roiset(mask_path: Path, roiset_path: Path, *, fingerprint=None) -> RoisetReport:
    """Write ``roiset_path`` (a zip of ``Cell_<id>.roi``) for the label mask in
    ``mask_path`` (``.npy``).

    Incremental: ``<roiset>.index.json`` keeps, per cell, the sha1 of its crop
    and its bounding box; a cell that has not changed reuses its entry from the
    previous zip. ``fingerprint`` (any JSON value, from the caller) is stored
    so ``previous_report`` can skip an unchanged mask. The zip is written to a
    temp file and moved into place.
    """
    mask_path, roiset_path = Path(mask_path), Path(roiset_path)
    labels = np.load(mask_path, allow_pickle=False)
    if labels.ndim != 2:
        raise ValueError("mask must be 2-D")
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int64)

    old = _load_index(roiset_path).get("cells", {})
    old_zip = _PreviousZip(roiset_path) if old else _PreviousZip(None)

    cells: dict[str, dict] = {}
    lossy: list[int] = []
    reused = 0
    roiset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = roiset_path.with_name(f"{roiset_path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb", buffering=1 << 20) as raw:
            zf = _StoredZipWriter(raw)
            for i, sl in enumerate(ndi.find_objects(labels)):
                if sl is None:
                    continue
                cid = i + 1
                crop = labels[sl] == cid
                top, left = sl[0].start, sl[1].start
                digest = _crop_digest(crop)
                bbox = [top, left, sl[0].stop, sl[1].stop]
                name = f"Cell_{cid}.roi"
                prev = old.get(str(cid))
                data = None
                if prev and prev.get("sha1") == digest and prev.get("bbox") == bbox:
                    data = old_zip.get(name)
                if data is not None:
                    exact = bool(prev.get("exact"))
                    reused += 1
                else:
                    data, exact = encode_cell_roi(crop, top, left, f"Cell_{cid}")
                zf.write(name, data)
                cells[str(cid)] = {"sha1": digest, "bbox": bbox, "exact": exact}
                if not exact:
                    lossy.append(cid)
            zf.close()
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    report = RoisetReport(n_cells=len(cells), lossy_ids=lossy, reused=reused)
    # The sidecar is removed before the zip changes and rewritten after it, so a
    # crash in between leaves no index that disagrees with the zip.
    index_path(roiset_path).unlink(missing_ok=True)
    try:
        replace_retrying(tmp, roiset_path, timeout=1.0)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    _write_index(roiset_path, {"version": INDEX_VERSION, "fingerprint": fingerprint,
                               "report": asdict(report), "cells": cells})
    return report


def _write_index(roiset_path: Path, data: dict) -> None:
    path = index_path(roiset_path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, separators=(",", ":")))
    try:
        replace_retrying(tmp, path, timeout=1.0)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
