"""ImageJ ROI decoding, RoiSet writing and ROI import.

Two independent references are used.

1. The ImageJ format, from ``ij/io/RoiDecoder.java`` / ``RoiEncoder.java``
   (written out here so the fixtures below can be checked by eye). A ``.roi``
   is big-endian. Header, 64 bytes::

       0  "Iout"          4  version (short)   6  type (byte: 0 polygon, 1 rect,
       2 oval, 3 line, 4 freeline, 5 polyline, 7 freehand, 8 traced, 9 angle,
       10 point)          8  top   10 left   12 bottom   14 right (shorts, read
       with getShort: below -5000 means unsigned)   16 n coordinates (unsigned
       short; 0 = the int at 18)   18..33 four floats (sub-pixel rect x, y, w,
       h; line ends)   34 stroke width   36 shape-ROI size (int)   40 stroke
       colour   44 fill colour   48 subtype (1 text, 3 ellipse, 4 image, 5
       rotated rect)   50 options (128 = sub-pixel resolution)   56 position
       60 header2 offset (int)

   Coordinates at 64: all n x shorts, then all n y shorts, relative to
   (left, top); with sub-pixel resolution (version >= 222) then n x floats
   and n y floats, absolute. A composite ROI is type 1 with a non-zero shape
   size: that many floats at 64, a ``java.awt.geom.PathIterator`` path —
   segment type (0 MOVETO, 1 LINETO, 2 QUADTO, 3 CUBICTO, 4 CLOSE) followed by
   its 2/2/4/6/0 coordinates — in image coordinates, filled even-odd.
   Header2 (64 bytes at its offset): 4/8/12 c/z/t position, 16 name offset,
   20 name length in UTF-16BE characters.

2. ``roifile`` (Christoph Gohlke's reader/writer of ImageJ ROIs, present in
   the venv as a dependency of cellpose and tifffile; NOT a runtime
   dependency of CellQuant). Every ROI type we write is read back by it and
   every type we read is written by it.

Neither is ImageJ itself: Fiji is never launched by the tests.
"""
import io
import json
import os
import struct
import time
import tracemalloc
import zipfile
import zlib

import numpy as np
import pytest
from scipy import ndimage as ndi

from cellquant.core.io import roi_export
from cellquant.core.io.roi_export import (
    RoiShape, create_imagej_roi_bytes, decode_roi, load_imagej_roi, load_roiset)
from cellquant.editor import roi_import, roiset
from cellquant.editor.roi_import import compose, import_rois, rasterize, rasterize_rois
from cellquant.editor.roiset import (
    encode_cell_roi, index_path, previous_report, write_roiset)
from tests.editor.conftest import API, get_prepare, make_mask

roifile = pytest.importorskip("roifile")
from roifile import ROI_TYPE, ImagejRoi  # noqa: E402


# ── hand-built ROI bytes ──────────────────────────────────────────────────


def header(rtype, top, left, bottom, right, n=0, *, version=227, options=0, shape_size=0,
           box=None, subtype=0, hdr2=0):
    h = bytearray(64)
    h[0:4] = b"Iout"
    struct.pack_into(">h", h, 4, version)
    h[6] = rtype
    struct.pack_into(">hhhh", h, 8, *(_s16(v) for v in (top, left, bottom, right)))
    struct.pack_into(">H", h, 16, n)
    if box:
        struct.pack_into(">ffff", h, 18, *box)
    struct.pack_into(">i", h, 36, shape_size)
    struct.pack_into(">h", h, 48, subtype)
    struct.pack_into(">h", h, 50, options)
    struct.pack_into(">i", h, 60, hdr2)
    return h


def _s16(v):
    return v - 65536 if v > 32767 else v


def int_coords(xs, ys):
    return struct.pack(f">{len(xs)}h", *map(_s16, xs)) + struct.pack(f">{len(ys)}h", *map(_s16, ys))


def float_coords(xs, ys):
    return struct.pack(f">{len(xs)}f", *xs) + struct.pack(f">{len(ys)}f", *ys)


def polygon_bytes(rtype, pts, left, top, *, sub=None):
    """ImageJ polygon-like ROI: ``pts`` are absolute (x, y) integer vertices."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    n = len(pts)
    h = header(rtype, top, left, max(ys), max(xs), n, options=128 if sub else 0, version=228)
    body = int_coords([x - left for x in xs], [y - top for y in ys])
    if sub:
        body += float_coords([p[0] for p in sub], [p[1] for p in sub])
    return bytes(h) + body


def with_name(data: bytes, name: str) -> bytes:
    """``data`` with a header2 holding ``name`` appended."""
    d = bytearray(data)
    at = len(d)
    struct.pack_into(">i", d, 60, at)
    h2 = bytearray(64)
    struct.pack_into(">ii", h2, 16, at + 64, len(name))
    return bytes(d) + bytes(h2) + name.encode("utf-16-be")


POLY = polygon_bytes(0, [(10, 20), (30, 20), (30, 40), (10, 40)], left=10, top=20)
TRACED = polygon_bytes(8, [(2, 2), (5, 2), (5, 4), (3, 4), (3, 5), (2, 5)], left=2, top=2)
FREEHAND_SUBPIXEL = polygon_bytes(
    7, [(1, 1), (4, 1), (4, 4)], left=1, top=1, sub=[(1.5, 1.25), (4.5, 1.25), (4.5, 4.75)])
RECT = bytes(header(1, 7, 3, 12, 9))                     # x 3..9, y 7..12
OVAL = bytes(header(2, 0, 0, 10, 20))
LINE = bytes(header(3, 0, 0, 5, 5, box=(0, 0, 5, 5)))
POINT = bytes(header(10, 0, 0, 0, 0, 1)) + int_coords([0], [0])
ANGLE = polygon_bytes(9, [(0, 0), (5, 0), (5, 5)], left=0, top=0)
TEXT = bytes(header(1, 0, 0, 5, 5, subtype=1))
# outer square 0..12 and an inner square 4..8, as one composite path
_PATH = [0, 0, 0, 1, 12, 0, 1, 12, 12, 1, 0, 12, 4,
         0, 4, 4, 1, 8, 4, 1, 8, 8, 1, 4, 8, 4]
COMPOSITE_HOLE = bytes(header(1, 0, 0, 12, 12, shape_size=len(_PATH))) + struct.pack(
    f">{len(_PATH)}f", *_PATH)


def test_decode_each_roi_type():
    kinds = [decode_roi(b).kind for b in
             (POLY, FREEHAND_SUBPIXEL, TRACED, RECT, OVAL, COMPOSITE_HOLE)]
    assert kinds == ["polygon", "freehand", "traced", "rect", "oval", "composite"]
    for not_area in (LINE, POINT, ANGLE, TEXT):
        assert decode_roi(not_area) is None


def test_decode_geometry():
    assert decode_roi(POLY).polygons[0].tolist() == [[10, 20], [30, 20], [30, 40], [10, 40]]
    assert decode_roi(TRACED).polygons[0].tolist() == [[2, 2], [5, 2], [5, 4], [3, 4], [3, 5], [2, 5]]
    assert decode_roi(FREEHAND_SUBPIXEL).polygons[0].tolist() == [[1.5, 1.25], [4.5, 1.25], [4.5, 4.75]]
    assert decode_roi(RECT).rect == (3.0, 7.0, 6.0, 5.0)
    assert decode_roi(OVAL).oval == (0.0, 0.0, 20.0, 10.0)
    comp = decode_roi(COMPOSITE_HOLE)
    assert [p.shape for p in comp.polygons] == [(4, 2), (4, 2)]


def test_coordinates_are_all_x_then_all_y():
    # Asymmetric so that interleaving (x0, y0, x1, y1, ...) would read differently.
    pts = [(0, 0), (9, 0), (9, 2), (4, 7)]
    data = bytes(header(0, 0, 0, 7, 9, 4, version=228)) + struct.pack(">8h", 0, 9, 9, 4, 0, 0, 2, 7)
    assert decode_roi(data).polygons[0].tolist() == [list(p) for p in pts]


def test_decode_subpixel_rect():
    data = bytes(header(1, 0, 0, 0, 0, options=128, version=228, box=(1.5, 2.5, 3.25, 4.75)))
    assert decode_roi(data).rect == (1.5, 2.5, 3.25, 4.75)


def test_decode_bounds_above_32767_are_unsigned():
    pts = [(40000, 5), (40010, 5), (40010, 9), (40000, 9)]
    shape = decode_roi(polygon_bytes(0, pts, left=40000, top=5))
    assert shape.polygons[0][:, 0].tolist() == [40000, 40010, 40010, 40000]


def test_decode_composite_path_is_in_image_coordinates():
    # The header bounds say (20, 10); the path is absolute, so it is not shifted.
    path = [0, 20, 10, 1, 24, 10, 1, 24, 14, 1, 20, 14, 4]
    data = bytes(header(1, 10, 20, 14, 24, shape_size=len(path))) + struct.pack(f">{len(path)}f", *path)
    assert decode_roi(data).polygons[0].min(axis=0).tolist() == [20, 10]
    near_origin = [0, 0, 0, 1, 4, 0, 1, 4, 4, 1, 0, 4, 4]
    data = bytes(header(1, 10, 20, 14, 24, shape_size=len(near_origin))) + struct.pack(
        f">{len(near_origin)}f", *near_origin)
    assert decode_roi(data).polygons[0].min(axis=0).tolist() == [0, 0]


def test_decode_curves_are_flattened():
    quad = [0, 0, 0, 2, 5, 0, 5, 5, 4]          # MOVETO, QUADTO, close
    shape = decode_roi(bytes(header(1, 0, 0, 5, 5, shape_size=len(quad))) + struct.pack(f">{len(quad)}f", *quad))
    assert shape.kind == "composite" and len(shape.polygons[0]) == 9


def test_decode_name_from_header2():
    assert decode_roi(with_name(POLY, "nucleus 3")).name == "nucleus 3"
    assert decode_roi(POLY).name is None


def test_decode_rejects_non_roi_and_truncated():
    with pytest.raises(ValueError):
        decode_roi(b"PK\x03\x04" + bytes(100))
    with pytest.raises(ValueError):
        decode_roi(b"Iout")
    with pytest.raises(ValueError, match="shorter"):
        decode_roi(POLY[:70])


@pytest.mark.parametrize("data, why", [
    # n says 60000 points, 16 bytes follow
    (bytes(header(0, 0, 0, 5, 5, 60000)) + bytes(16), "shorter"),
    # n = 0 means the int at 18: 2**31 - 1 points
    (bytes(header(0, 0, 0, 5, 5, 0, box=(0, 0, 0, 0))[:18]) + struct.pack(">i", 2**31 - 1)
     + bytes(header(0, 0, 0, 5, 5))[22:] + bytes(64), "shorter"),
    # a composite path of 2**31 - 1 floats
    (bytes(header(1, 0, 0, 5, 5, shape_size=2**31 - 1)) + bytes(64), "shorter"),
    # sub-pixel flag: 12 bytes per point are needed, 4 are there
    (bytes(header(0, 0, 0, 5, 5, 4, version=228, options=128)) + bytes(16), "shorter"),
    # a path with an unknown segment
    (bytes(header(1, 0, 0, 5, 5, shape_size=3)) + struct.pack(">3f", 9, 0, 0), "unknown segment"),
    # NaN coordinates
    (bytes(header(0, 0, 0, 5, 5, 3, version=228, options=128)) + bytes(12)
     + struct.pack(">6f", float("nan"), 1, 2, 0, 1, 2), "not numbers"),
    # a rectangle with no area
    (bytes(header(1, 5, 5, 5, 9)), "no area"),
])
def test_malformed_headers_are_refused_before_allocating(data, why):
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=why):
            decode_roi(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20


# ── roifile as the independent oracle ─────────────────────────────────────


def rf_rect(left, top, right, bottom, roitype=ROI_TYPE.RECT, name=""):
    r = ImagejRoi()
    r.version, r.roitype, r.name = 228, roitype, name
    r.left, r.top, r.right, r.bottom = left, top, right, bottom
    return r


def test_roifile_written_rois_decode_to_the_same_geometry():
    cases = []
    poly = ImagejRoi.frompoints(np.array([[3, 4], [20, 4], [11, 15]]), name="tri")
    poly.roitype = ROI_TYPE.POLYGON
    cases.append(("polygon", poly))
    cases.append(("freehand", ImagejRoi.frompoints(
        np.array([[1.25, 2.5], [10.75, 2.5], [10.75, 8.5], [3.5, 9.25]]), name="sub", c=1, z=2, t=3)))
    big = ImagejRoi.frompoints(np.array([[61000, 3], [61010, 3], [61010, 9]]), name="beyond 60535")
    cases.append(("freehand", big))
    traced = ImagejRoi.frompoints(np.array([[2, 2], [5, 2], [5, 4], [2, 4]]), name="Cell_12")
    traced.roitype = ROI_TYPE.TRACED
    cases.append(("traced", traced))
    for kind, r in cases:
        shape = decode_roi(r.tobytes())
        assert shape.kind == kind and shape.name == r.name
        np.testing.assert_allclose(shape.polygons[0], r.coordinates(), err_msg=kind)

    rect = decode_roi(rf_rect(3, 7, 9, 12, name="box").tobytes())
    assert (rect.kind, rect.rect, rect.name) == ("rect", (3.0, 7.0, 6.0, 5.0), "box")
    oval = decode_roi(rf_rect(0, 0, 20, 10, ROI_TYPE.OVAL).tobytes())
    assert (oval.kind, oval.oval) == ("oval", (0.0, 0.0, 20.0, 10.0))


def test_roifile_more_than_65535_points_use_the_int_count():
    t = np.linspace(0, 2 * np.pi, 70000, endpoint=False)
    pts = np.column_stack([500 + 400 * np.cos(t), 500 + 400 * np.sin(t)]).astype(np.float32)
    r = ImagejRoi.frompoints(pts, name="many")
    r.roitype = ROI_TYPE.POLYGON
    data = r.tobytes()
    assert struct.unpack_from(">H", data, 16)[0] == 0
    shape = decode_roi(data)
    assert shape.polygons[0].shape == (70000, 2)
    np.testing.assert_allclose(shape.polygons[0], r.coordinates())


def test_roifile_composite_with_a_hole():
    r = rf_rect(0, 0, 12, 12)
    r.multi_coordinates = np.array(_PATH, np.float32)
    r.shape_roi_size = len(_PATH)
    shape = decode_roi(r.tobytes())
    ours = shape.polygons
    theirs = r.coordinates(multi=True)                       # roifile closes each subpath
    assert len(ours) == len(theirs) == 2
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a, b[:-1])
    labels, _ = rasterize_rois([("c", shape)], (14, 14))
    assert (labels == 1).sum() == 12 * 12 - 4 * 4 and labels[5, 5] == 0


def _inside_by_centres(coords, shape):
    """Pixels whose centre is inside ``coords`` (a simple polygon), by matplotlib:
    an implementation independent of ours."""
    from matplotlib.path import Path as MplPath
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    centres = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    return MplPath(coords).contains_points(centres).reshape(shape)


def test_written_rois_read_by_roifile_and_rasterised_independently(tmp_path):
    rng = np.random.default_rng(11)
    noise = ndi.gaussian_filter(rng.random((90, 110)), 1.5) > 0.52
    labels, n = ndi.label(noise)
    mp, zp = save_mask(tmp_path, labels)
    report = write_roiset(mp, zp)
    rois = roifile.roiread(zp)                               # the whole zip, by roifile
    assert len(rois) == n
    for r in rois:
        assert r.roitype == ROI_TYPE.TRACED and r.version == 228
        cid = int(r.name.split("_")[1])
        cell = labels == cid
        comps, k = ndi.label(cell)
        biggest = comps == (np.argmax(np.bincount(comps.ravel())[1:]) + 1) if k > 1 else cell
        got = _inside_by_centres(r.coordinates(), labels.shape)
        filled = ndi.binary_fill_holes(biggest, structure=np.ones((3, 3), bool))
        assert np.array_equal(got, filled), cid
        assert (cid in report.lossy_ids) == (k > 1 or not np.array_equal(filled, cell))


def test_written_subpixel_roi_read_by_roifile():
    data, exact = encode_cell_roi(np.ones((2, 3), bool), 5, 40000, "Cell_8")
    r = ImagejRoi.frombytes(data)
    assert exact and r.roitype == ROI_TYPE.TRACED and r.name == "Cell_8"
    assert r.subpixelresolution
    assert sorted(map(tuple, r.coordinates().tolist())) == [(40000, 5), (40000, 7), (40003, 5), (40003, 7)]


def test_written_roi_with_more_than_65535_vertices_read_by_roifile():
    crop = np.zeros((2, 70001), bool)
    crop[0, 0::2] = True                       # a comb: a long boundary
    crop[1, :] = True
    data, exact = encode_cell_roi(crop, 0, 0, "Cell_1")
    r = ImagejRoi.frombytes(data)
    assert r.n_coordinates > 65535 and struct.unpack_from(">H", data, 16)[0] == 0
    np.testing.assert_array_equal(r.coordinates(), decode_roi(data).polygons[0])
    labels, _ = rasterize_rois([("Cell_1", decode_roi(data))], crop.shape)
    assert exact and np.array_equal(labels == 1, crop)


# ── the Export screen's encoder (x/y layout regression) ───────────────────


def test_export_encoder_writes_all_x_then_all_y():
    contour = np.array([[10., 20.], [10., 25.], [14., 25.], [16., 21.]])  # (y, x)
    data = create_imagej_roi_bytes(contour)
    r = ImagejRoi.frombytes(data)
    assert r.coordinates().tolist() == [[20, 10], [25, 10], [25, 14], [21, 16]]
    assert load_imagej_roi(data).tolist() == contour.tolist()


def test_export_zip_is_read_by_roifile(tmp_path):
    m = np.zeros((30, 30), np.int32)
    m[5:15, 4:20] = 3
    path, n = roi_export.save_rois_imagej(m, tmp_path / "export rois.zip")
    rois = roifile.roiread(path)
    assert n == 1 and len(rois) == 1
    xy = rois[0].coordinates()
    assert xy[:, 0].min() >= 3 and xy[:, 0].max() <= 20 and xy[:, 1].min() >= 4 and xy[:, 1].max() <= 15


# ── loading files: zip container and untrusted input ──────────────────────


def test_load_roiset_reads_roi_and_zip_and_reports_skipped(tmp_path):
    zpath = tmp_path / "set dir" / "set.zip"
    zpath.parent.mkdir()
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("Cell_1.roi", POLY)
        zf.writestr("line.roi", LINE)
        zf.writestr("Cell_2.roi", RECT)
        zf.writestr("roi_metadata.csv", "CellID\n1\n")
    skipped = []
    loaded = load_roiset(zpath, skipped)
    assert [(n, s.kind) for n, s in loaded] == [("Cell_1", "polygon"), ("Cell_2", "rect")]
    assert skipped == ["line: a straight line, not an area"]
    single = tmp_path / "one.roi"
    single.write_bytes(TRACED)
    assert [(n, s.kind) for n, s in load_roiset(single)] == [("one", "traced")]
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        load_roiset(tmp_path / "bad.zip")


def test_roifile_written_zip_is_loaded(tmp_path):
    z = tmp_path / "from roifile.zip"
    rois = [ImagejRoi.frompoints(np.array([[1, 1], [6, 1], [6, 5]]), name=f"r{i}") for i in range(3)]
    roifile.roiwrite(z, rois)
    assert [n for n, _ in load_roiset(z)] == ["r0", "r1", "r2"]


def test_zip_paths_are_names_only_and_nothing_is_extracted(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../escape/Cell_3.roi", TRACED)
        zf.writestr("C:\\Windows\\Cell_4.roi", RECT)
        zf.writestr("dir/", b"")
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert [n for n, _ in load_roiset(z)] == ["Cell_3", "Cell_4"]
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_zip_entry_count_is_bounded_before_the_directory_is_read(tmp_path, monkeypatch):
    z = tmp_path / "many.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i in range(20):
            zf.writestr(f"r{i}.roi", RECT)
    monkeypatch.setattr(roi_export, "MAX_ZIP_ENTRIES", 10)
    read_dir = []
    real = zipfile.ZipFile._RealGetContents
    monkeypatch.setattr(zipfile.ZipFile, "_RealGetContents", lambda self: (read_dir.append(1), real(self)))
    with pytest.raises(ValueError, match="20 entries"):
        load_roiset(z)
    assert read_dir == [], "the central directory must not be parsed"


def test_entry_count_is_read_from_the_end_record_without_zipfile(tmp_path):
    from cellquant.core.io.roi_export import _zip_entry_count

    def count(path):
        with open(path, "rb") as f:
            return _zip_entry_count(f)

    small = tmp_path / "small.zip"
    with zipfile.ZipFile(small, "w") as zf:
        for i in range(3):
            zf.writestr(f"r{i}.roi", RECT)
        # A fake end record inside the comment, claiming 9 entries.
        zf.comment = b"x" + b"PK\x05\x06" + struct.pack("<HHHHIIH", 0, 0, 9, 9, 0, 0, 0) + b"tail"
    assert count(small) == 3
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w"):
        pass
    assert count(empty) == 0
    big = tmp_path / "zip64.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(65536):
            zf.writestr(zipfile.ZipInfo(f"{i}.roi"), b"")
    big.write_bytes(buf.getvalue())
    assert b"PK\x06\x06" in big.read_bytes()[-200:]
    assert count(big) == 65536
    for bad in (b"", b"PK\x05\x06", b"not a zip at all" * 10, big.read_bytes()[:-150] + bytes(150)):
        p = tmp_path / "bad.zip"
        p.write_bytes(bad)
        with pytest.raises(zipfile.BadZipFile):
            count(p)


def test_zip_bomb_entries_are_skipped_by_declared_and_actual_size(tmp_path, monkeypatch):
    monkeypatch.setattr(roi_export, "MAX_ROI_BYTES", 4096)
    z = tmp_path / "bomb.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.roi", RECT + bytes(1_000_000))           # 1 MB of zeros, ~1 kB packed
        zf.writestr("ok.roi", RECT)
    skipped = []
    assert [n for n, _ in load_roiset(z, skipped)] == ["ok"]
    assert skipped == ["big: larger than 0 MB"]

    # A lie: the directory says 64 bytes, the data inflates to 1 MB.
    raw = bytearray(z.read_bytes())
    for sig, off in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
        at = raw.find(sig)
        struct.pack_into("<I", raw, at + off, 64)                # uncompressed size of "big.roi"
    liar = tmp_path / "liar.zip"
    liar.write_bytes(bytes(raw))
    monkeypatch.setattr(roi_export, "MAX_ROI_BYTES", 64 << 20)
    tracemalloc.start()
    try:
        skipped = []
        names = [n for n, _ in load_roiset(liar, skipped)]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert names == ["ok"] and skipped and skipped[0].startswith("big: damaged")
    assert peak < 512 << 10, "never more than the declared size is inflated"


def test_zip_total_bytes_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(roi_export, "MAX_ZIP_TOTAL_BYTES", 3 * len(RECT))
    z = tmp_path / "total.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i in range(5):
            zf.writestr(f"r{i}.roi", RECT)
    skipped = []
    assert len(load_roiset(z, skipped)) == 3
    assert skipped == ["2 ROIs not read: the ROI set is larger than 0 MB"]


def test_damaged_entries_are_skipped_never_fatal(tmp_path):
    z = tmp_path / "damaged.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.roi", RECT)
        zf.writestr("b.roi", POLY)
        zf.writestr("c.roi", b"garbage!" * 20)
        zf.writestr("d.roi", POLY[:70])
    raw = bytearray(z.read_bytes())
    at = raw.find(b"PK\x03\x04", raw.find(b"b.roi"))                 # flip a byte in b's data
    data_at = raw.find(POLY[:8])
    raw[data_at + 20] ^= 0xFF
    (tmp_path / "damaged2.zip").write_bytes(bytes(raw))
    skipped = []
    names = [n for n, _ in load_roiset(tmp_path / "damaged2.zip", skipped)]
    assert names == ["a"]
    assert [s.split(":")[0] for s in skipped] == ["b", "c", "d"]
    assert "damaged" in skipped[0] and at >= 0


def test_single_roi_file_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(roi_export, "MAX_ROI_BYTES", 100)
    p = tmp_path / "huge.roi"
    p.write_bytes(POLY + bytes(200))
    with pytest.raises(ValueError, match="too large"):
        load_roiset(p)


# ── rasterising ───────────────────────────────────────────────────────────


def raster(*named, shape=(20, 20)):
    return rasterize_rois(list(named), shape)


def test_rasterize_polygon_rect_oval_composite():
    labels, empty = raster(("a", decode_roi(TRACED)), shape=(8, 8))
    expect = np.zeros((8, 8), np.int32)
    expect[2:4, 2:5] = 1
    expect[4, 2] = 1
    assert np.array_equal(labels, expect) and empty == []

    labels, _ = raster(("r", decode_roi(RECT)), shape=(15, 15))
    assert (labels == 1).sum() == 30 and labels[7:12, 3:9].all()

    labels, _ = raster(("o", decode_roi(OVAL)), shape=(12, 22))
    assert labels[5, 10] == 1 and labels[0, 0] == 0 and labels[0, 1] == 0 and labels[5, 0] == 1

    labels, _ = raster(("c", decode_roi(COMPOSITE_HOLE)), shape=(14, 14))
    assert labels[2, 2] == 1 and labels[6, 6] == 0 and labels[4, 4] == 0 and labels[8, 8] == 1
    assert (labels == 1).sum() == 12 * 12 - 4 * 4


def test_rasterize_uses_pixel_centres_for_subpixel_polygons():
    # A square from (1.5, 1.5) to (4.5, 4.5): every edge passes through pixel centres.
    # ImageJ 1.54p counts a centre on the left/top edge out and on the right/bottom edge
    # in (lo < centre <= hi), so pixels 2..4 (tests/editor/imagej_oracle checked it).
    sq = np.array([[1.5, 1.5], [4.5, 1.5], [4.5, 4.5], [1.5, 4.5]])
    labels, _ = raster(("s", RoiShape("polygon", [sq])), shape=(8, 8))
    assert np.argwhere(labels == 1).min(axis=0).tolist() == [2, 2]
    assert np.argwhere(labels == 1).max(axis=0).tolist() == [4, 4]
    assert (labels == 1).sum() == 9


def test_rasterize_matches_an_independent_point_in_polygon_test():
    rng = np.random.default_rng(5)
    for _ in range(30):
        k = rng.integers(3, 12)
        ang = np.sort(rng.random(k)) * 2 * np.pi
        rad = 3 + 12 * rng.random(k)
        pts = np.column_stack([20 + rad * np.cos(ang), 20 + rad * np.sin(ang)]) + rng.random((k, 2)) * 0.37
        labels, _ = raster(("p", RoiShape("polygon", [pts])), shape=(40, 40))
        assert np.array_equal(labels == 1, _inside_by_centres(pts, (40, 40)))


def test_import_keeps_cell_ids_from_names():
    shapes = [("Cell_17", decode_roi(TRACED)), ("Cell_003", decode_roi(RECT))]
    labels, _ = rasterize_rois(shapes, (20, 20))
    assert set(np.unique(labels)) == {0, 3, 17}


def test_import_numbers_rois_in_order_when_names_are_not_cell_ids():
    for names in (["a", "b"], ["Cell_1", "Cell_1"], ["Cell_0", "Cell_2"], ["Cell_5", "x"],
                  ["Cell_1", "Cell_2147483648"]):
        labels, _ = rasterize_rois(list(zip(names, [decode_roi(TRACED), decode_roi(RECT)])), (20, 20))
        assert set(np.unique(labels)) == {0, 1, 2}, names


def test_largest_cell_id_is_kept_without_allocating_by_it():
    tracemalloc.start()
    try:
        labels, _ = rasterize_rois([("Cell_2147483647", decode_roi(RECT))], (20, 20))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert set(np.unique(labels)) == {0, 2147483647} and peak < 1 << 20


def test_later_roi_wins_an_overlap_and_outside_and_covered_rois_are_listed():
    a = decode_roi(RECT)                                     # x 3..9, y 7..12
    b = decode_roi(bytes(header(1, 9, 5, 14, 12)))           # x 5..12, y 9..14
    far = decode_roi(bytes(header(1, 100, 100, 110, 110)))   # outside a 20x20 image
    small = decode_roi(bytes(header(1, 10, 6, 11, 7)))       # one pixel, covered by b
    hidden = decode_roi(bytes(header(1, 10, 6, 11, 7)))
    r = rasterize([("p", a), ("hidden", hidden), ("q", b), ("far", far)], (20, 20))
    assert r.labels[10, 6] == 3 and r.labels[8, 4] == 1
    assert r.skipped == ["far: outside the image", "hidden: covered entirely by later ROIs"]
    assert r.n_drawn == 2 and small.rect == hidden.rect


def test_partly_outside_rois_are_cut_and_reported():
    edge = decode_roi(bytes(header(1, -3, 15, 5, 30)))
    r = rasterize([("edge", edge)], (20, 20))
    assert r.clipped == ["edge"] and r.skipped == []
    assert (r.labels == 1).sum() == 5 * 5


def test_huge_rois_cost_only_the_image(monkeypatch):
    # A rectangle and a polygon claiming coordinates near 60000 on a 64x64 image.
    huge_rect = decode_roi(bytes(header(1, 0, 0, 60000, 60000)))
    huge_poly = RoiShape("polygon", [np.array([[-1e9, -1e9], [1e9, -1e9], [0, 1e9]])])
    tracemalloc.start()
    try:
        r = rasterize([("rect", huge_rect), ("poly", huge_poly)], (64, 64))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert r.labels[32, 32] == 2 and r.clipped == ["rect", "poly"]
    assert peak < 4 << 20


def test_total_raster_work_is_bounded(monkeypatch):
    monkeypatch.setattr(roi_import, "RASTER_BUDGET_FACTOR", 3)
    full = decode_roi(bytes(header(1, 0, 0, 10, 10)))
    r = rasterize([(f"r{i}", full) for i in range(5)], (10, 10))
    # r0..r2 use the budget of 3 images; r3 and r4 are refused; r0 and r1 end up under r2.
    assert [s.split(":")[0] for s in r.skipped] == ["r3", "r4", "r0", "r1"]
    assert "cover too much" in r.skipped[0] and r.n_drawn == 1


def test_polygon_crossings_are_bounded(monkeypatch):
    monkeypatch.setattr(roi_import, "MAX_CROSSINGS_PER_ROI", 100)
    zig = np.array([[0, 0], [55, 0], [55, 55], [0, 55]], float)        # 2 edges x 55 rows
    r = rasterize([("zig", RoiShape("polygon", [zig]))], (60, 60))
    assert r.skipped == ["zig: too complex to draw"] and not r.labels.any()


def test_compose_add_offsets_ids_and_counts_overlaps():
    current = np.zeros((10, 10), np.uint16)
    current[0:4, 0:4] = 5
    current[6:9, 6:9] = 2
    imported = np.zeros((10, 10), np.int32)
    imported[2:6, 2:6] = 1                     # over cell 5
    imported[0:2, 8:10] = 2                    # on background
    c = compose(current, imported, "add")
    assert c.overlapped == 1 and c.labels.dtype == np.uint16
    assert c.labels[3, 3] == 6 and c.labels[0, 9] == 7 and c.labels[0, 0] == 5 and c.labels[7, 7] == 2
    r = compose(current, imported, "replace")
    assert np.array_equal(r.labels, imported) and r.overlapped == 0
    with pytest.raises(ValueError, match="free cell ids"):
        compose(np.full((2, 2), 2**31 - 2, np.int64), np.ones((2, 2), np.int32) * 5, "add")
    wide = compose(np.full((2, 2), 250, np.uint8), np.ones((2, 2), np.int32) * 10, "add")
    assert wide.labels.dtype == np.int32 and wide.labels[0, 0] == 260


def test_import_rois_counts_and_skips(tmp_path):
    z = tmp_path / "my rois.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("Cell_4.roi", TRACED)
        zf.writestr("l.roi", LINE)
        zf.writestr("Cell_9.roi", bytes(header(1, 100, 100, 110, 110)))
    r = import_rois(z, (20, 20))
    assert r.n_rois == 1
    assert sorted(r.skipped) == ["Cell_9: outside the image", "l: a straight line, not an area"]
    assert set(np.unique(r.labels)) == {0, 4}       # the decoded ROIs are all Cell_<n>: ids kept
    with pytest.raises(OSError):
        import_rois(tmp_path / "missing.zip", (20, 20))


# ── writing ───────────────────────────────────────────────────────────────


def save_mask(tmp_path, labels, name="cells_masks.npy"):
    folder = tmp_path / "out dir"
    folder.mkdir(exist_ok=True)
    p = folder / name
    np.save(p, labels.astype(np.int32))
    return p, folder / "RoiSet.zip"


def shapes_mask():
    m = np.zeros((40, 60), np.int32)
    m[1, 1] = 1                              # one pixel
    m[1, 5:7] = 2                            # 2x1
    m[5:7, 1] = 3                            # 1x2
    m[3:12, 10:20] = 4                       # rectangle
    m[15:25, 3:6] = 5                        # L shape
    m[22:25, 3:15] = 5
    m[2:14, 30:40] = 6                       # U shape (concave notch open to the top)
    m[2:9, 33:37] = 0
    m[2:9, 40:45] = 7                        # touches the U on its right side
    m[28:31, 28:31] = 8                      # pinch: bg pocket touching outside only diagonally
    m[29, 29] = 0
    m[30, 30] = 0
    m[33, 5:15] = 9                          # thin line
    m[35:39, 40:50] = 10
    return m


def test_exact_cells_round_trip_pixel_for_pixel(tmp_path):
    mask = shapes_mask()
    mp, zp = save_mask(tmp_path, mask)
    report = write_roiset(mp, zp)
    assert report.lossy_ids == [] and report.n_cells == len(np.unique(mask)) - 1
    labels, empty = rasterize_rois(load_roiset(zp), mask.shape)
    assert empty == [] and np.array_equal(labels, mask)


def test_encoded_roi_is_a_traced_roi_with_corner_vertices_and_its_name():
    crop = np.ones((3, 2), bool)
    data, exact = encode_cell_roi(crop, top=10, left=20, name="Cell_1")
    assert exact and data[:4] == b"Iout" and data[6] == 8
    shape = decode_roi(data)
    assert shape.kind == "traced" and shape.name == "Cell_1"
    assert sorted(map(tuple, shape.polygons[0].tolist())) == [(20, 10), (20, 13), (22, 10), (22, 13)]


def test_random_cells_round_trip_or_are_reported_lossy(tmp_path):
    rng = np.random.default_rng(3)
    noise = ndi.gaussian_filter(rng.random((120, 120)), 1.2) > 0.5
    labels, n = ndi.label(noise)                       # 4-connected cells, many with holes
    mp, zp = save_mask(tmp_path, labels)
    report = write_roiset(mp, zp)
    assert report.n_cells == n
    eight = np.ones((3, 3), bool)
    rois = dict(load_roiset(zp))
    lossy = set(report.lossy_ids)
    assert lossy, "the noise must produce some cells with holes"
    for cid in range(1, n + 1):
        cell = labels == cid
        filled = ndi.binary_fill_holes(cell, structure=eight)
        has_hole = int(filled.sum()) != int(cell.sum())
        assert (cid in lossy) == has_hole
        got = rasterize_rois([(f"Cell_{cid}", rois[f"Cell_{cid}"])], labels.shape)[0] == cid
        assert np.array_equal(got, filled), cid


def test_lossy_cells_are_reported(tmp_path):
    m = np.zeros((30, 40), np.int32)
    m[2:12, 2:12] = 1
    m[5:8, 5:8] = 0                       # ring: hole
    m[2:6, 20:24] = 2                     # exact
    m[15:25, 15:18] = 3                   # two fragments, the left one larger
    m[15:19, 25:27] = 3
    mp, zp = save_mask(tmp_path, m)
    report = write_roiset(mp, zp)
    assert report.lossy_ids == [1, 3]
    labels, _ = rasterize_rois(load_roiset(zp), m.shape)
    assert (labels == 1).sum() == 100                    # ring written as its outer boundary
    assert (labels == 3).sum() == 30 and not (labels[15:19, 25:27] == 3).any()  # largest fragment only
    assert np.array_equal(labels == 2, m == 2)


def test_coordinates_beyond_32767_use_subpixel_and_round_trip(tmp_path):
    m = np.zeros((8, 40000), np.int32)
    m[2:6, 39990:39998] = 1
    m[1:3, 5:9] = 2
    mp, zp = save_mask(tmp_path, m)
    assert write_roiset(mp, zp).lossy_ids == []
    with zipfile.ZipFile(zp) as zf:
        big, small = zf.read("Cell_1.roi"), zf.read("Cell_2.roi")
    assert struct.unpack_from(">h", big, 4)[0] == 228 and struct.unpack_from(">h", big, 50)[0] & 128
    assert not struct.unpack_from(">h", small, 50)[0] & 128
    assert ImagejRoi.frombytes(big).coordinates()[:, 0].min() == 39990
    labels, _ = rasterize_rois(load_roiset(zp), m.shape)
    assert np.array_equal(labels, m)


def test_sparse_huge_label_values_do_not_allocate_by_value(tmp_path):
    m = np.zeros((64, 64), np.int64)
    m[2:5, 2:5] = 1
    m[10:12, 10:14] = 4_000_000_000
    mp = tmp_path / "huge ids_masks.npy"
    np.save(mp, m)
    tracemalloc.start()
    try:
        report = write_roiset(mp, tmp_path / "huge ids_RoiSet.zip")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert report.n_cells == 2 and peak < 8 << 20
    assert [n for n, _ in load_roiset(tmp_path / "huge ids_RoiSet.zip")] == ["Cell_1", "Cell_4000000000"]


def make_cells(n=50):
    m = np.zeros((20, 10 * n), np.int32)
    for i in range(n):
        m[4:12, 10 * i + 2:10 * i + 8] = i + 1
    return m


def test_roiset_is_incremental(tmp_path):
    m = make_cells(50)
    mp, zp = save_mask(tmp_path, m)
    first = write_roiset(mp, zp)
    assert (first.n_cells, first.reused) == (50, 0)
    again = write_roiset(mp, zp)
    assert (again.n_cells, again.reused) == (50, 50)

    m[m == 17] = 0
    np.save(mp, m)
    report = write_roiset(mp, zp)
    assert report.reused == 49 and report.n_cells == 49
    with zipfile.ZipFile(zp) as zf:
        assert "Cell_17.roi" not in zf.namelist() and len(zf.namelist()) == 49

    m[5:8, 12:15] = 0                      # edit cell 2 only
    np.save(mp, m)
    report = write_roiset(mp, zp)
    assert report.reused == 48
    labels, _ = rasterize_rois(load_roiset(zp), m.shape)
    assert np.array_equal(labels, m)


def test_a_roiset_saved_over_by_someone_else_is_never_reused(tmp_path):
    """Fiji's ROI Manager can save over RoiSet.zip: its entries must not be taken for ours."""
    m = make_cells(5)
    mp, zp = save_mask(tmp_path, m)
    write_roiset(mp, zp, fingerprint={"size": 1})
    foreign = [ImagejRoi.frompoints(np.array([[0, 0], [3, 0], [3, 3]]), name=f"Cell_{i}") for i in range(1, 6)]
    zp.unlink()
    roifile.roiwrite(zp, foreign)
    assert previous_report(zp, {"size": 1}) is None, "a stale RoiSet is never current"
    report = write_roiset(mp, zp, fingerprint={"size": 1})
    assert report.reused == 0
    labels, _ = rasterize_rois(load_roiset(zp), m.shape)
    assert np.array_equal(labels, m)


def zip_entries_like_a_stream_reader(raw: bytes):
    """Walk local headers from the start as Java's ZipInputStream does and
    return ``[(name, flags, method, data)]``, checking each one."""
    out, at = [], 0
    while raw[at:at + 4] == b"PK\x03\x04":
        (_v, flags, method, _t, _d, crc, csize, usize, nlen, xlen) = struct.unpack_from("<HHHHHIIIHH", raw, at + 4)
        name = raw[at + 30:at + 30 + nlen]
        data = raw[at + 30 + nlen + xlen:at + 30 + nlen + xlen + csize]
        assert not flags & 0x08, "no data descriptors"
        assert method == 0 and csize == usize == len(data) and zlib.crc32(data) == crc
        out.append((name.decode("utf-8" if flags & 0x800 else "cp437"), flags, method, data))
        at += 30 + nlen + xlen + csize
    assert raw[at:at + 4] == b"PK\x01\x02", "the central directory follows the last entry"
    return out


def test_zip_reads_like_imagej_reads_it(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(4))
    write_roiset(mp, zp)
    raw = zp.read_bytes()
    entries = zip_entries_like_a_stream_reader(raw)
    names = [e[0] for e in entries]
    assert names == ["Cell_1.roi", "Cell_2.roi", "Cell_3.roi", "Cell_4.roi"]
    assert len(set(names)) == len(names) and all(n.endswith(".roi") for n in names)
    assert all(e[1] == 0 for e in entries), "ASCII names: no UTF-8 flag needed"
    assert b"PK\x06\x06" not in raw, "no zip64 below 65536 entries"
    with zipfile.ZipFile(zp) as zf:
        assert zf.testzip() is None


@pytest.mark.slow
def test_more_than_65535_cells_use_zip64_and_read_back(tmp_path):
    m = np.zeros((520, 520), np.int32)
    m[::2, ::2] = np.arange(1, 260 * 260 + 1).reshape(260, 260)      # 67 600 one-pixel cells
    mp, zp = save_mask(tmp_path, m)
    report = write_roiset(mp, zp)
    assert report.n_cells == 67600 and report.lossy_ids == []
    raw = zp.read_bytes()
    assert b"PK\x06\x06" in raw and b"PK\x06\x07" in raw
    assert len(zip_entries_like_a_stream_reader(raw)) == 67600
    with zipfile.ZipFile(zp) as zf:
        assert zf.testzip() is None
        assert len(zf.namelist()) == 67600
        assert decode_roi(zf.read("Cell_67600.roi")).polygons[0].min(axis=0).tolist() == [518, 518]
    assert len(roifile.roiread(zp)) == 67600
    assert write_roiset(mp, zp).reused == 67600


def test_roiset_survives_a_missing_or_stale_sidecar(tmp_path):
    m = make_cells(5)
    mp, zp = save_mask(tmp_path, m)
    write_roiset(mp, zp)
    index_path(zp).write_text("{ not json", encoding="utf-8")
    assert write_roiset(mp, zp).reused == 0
    index_path(zp).unlink()
    assert write_roiset(mp, zp).reused == 0
    idx = json.loads(index_path(zp).read_text())
    assert set(idx["cells"]) == {"1", "2", "3", "4", "5"} and idx["cells"]["1"]["bbox"] == [4, 2, 12, 8]


def test_previous_report_needs_the_same_fingerprint_and_the_same_zip(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(3))
    assert previous_report(zp, {"size": 1}) is None
    report = write_roiset(mp, zp, fingerprint={"size": 1})
    assert previous_report(zp, {"size": 1}) == report
    assert previous_report(zp, {"size": 2}) is None
    assert previous_report(zp, None) is None
    data = bytearray(zp.read_bytes())
    data[-30] ^= 1
    zp.write_bytes(bytes(data))
    assert previous_report(zp, {"size": 1}) is None
    zp.unlink()
    assert previous_report(zp, {"size": 1}) is None


def test_write_leaves_no_temp_files_and_replaces_atomically(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(3))
    write_roiset(mp, zp)
    write_roiset(mp, zp)
    assert sorted(p.name for p in zp.parent.iterdir()) == [
        "RoiSet.zip", "RoiSet.zip.index.json", "cells_masks.npy"]


def test_temp_files_are_created_exclusively(tmp_path, monkeypatch):
    mp, zp = save_mask(tmp_path, make_cells(3))
    monkeypatch.setattr(roiset.secrets, "token_hex", lambda n: "0" * (2 * n))
    planted = zp.with_name(f"RoiSet.zip.tmp-{os.getpid()}-{'0' * 16}")
    planted.write_bytes(b"someone else's")
    with pytest.raises(FileExistsError):
        write_roiset(mp, zp)
    assert planted.read_bytes() == b"someone else's"


def test_a_planted_link_is_not_read_as_the_previous_roiset(tmp_path):
    m = make_cells(3)
    mp, zp = save_mask(tmp_path, m)
    write_roiset(mp, zp, fingerprint={"size": 1})
    victim = tmp_path / "victim.zip"
    os.replace(zp, victim)
    try:
        os.symlink(victim, zp)
    except OSError:
        pytest.skip("this account cannot create symbolic links (a skip is not a pass)")
    assert previous_report(zp, {"size": 1}) is None
    assert write_roiset(mp, zp, fingerprint={"size": 1}).reused == 0
    assert not zp.is_symlink() and victim.exists()


def test_max_cells_writes_nothing(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(5))
    r = write_roiset(mp, zp, max_cells=4)
    assert (r.written, r.n_cells) == (False, 5) and not zp.exists()


def test_empty_mask_writes_an_empty_roiset(tmp_path):
    mp, zp = save_mask(tmp_path, np.zeros((5, 5), np.int32))
    report = write_roiset(mp, zp)
    assert (report.n_cells, report.lossy_ids) == (0, [])
    assert load_roiset(zp) == []


@pytest.mark.slow
def test_roiset_perf_100k_cells(tmp_path):
    n_side = 316                                   # 316 * 316 = 99 856 cells
    size = 16384
    labels = np.zeros((size, size), np.int32)
    step = size // n_side                          # 51 px pitch
    ids = np.arange(1, n_side * n_side + 1, dtype=np.int32).reshape(n_side, n_side)
    block = np.repeat(np.repeat(ids, step, axis=0), step, axis=1)
    inner = np.zeros((step, step), bool)
    inner[10:40, 10:40] = True                     # 30x30 squares with a margin
    tile = np.tile(inner, (n_side, n_side))
    labels[:n_side * step, :n_side * step] = np.where(tile, block, 0)
    del block, tile
    mp, zp = save_mask(tmp_path, labels)
    t0 = time.perf_counter()
    first = write_roiset(mp, zp)
    t_first = time.perf_counter() - t0
    assert first.n_cells == n_side * n_side and first.lossy_ids == []
    labels[labels == 5000] = 0
    np.save(mp, labels)
    t0 = time.perf_counter()
    second = write_roiset(mp, zp)
    t_second = time.perf_counter() - t0
    assert second.reused == first.n_cells - 1
    print(f"RoiSet 100k cells: first {t_first:.1f} s, incremental {t_second:.1f} s")
    assert t_first < 60 and t_second < 10, (t_first, t_second)


# ── the engine endpoints ──────────────────────────────────────────────────


def mask_file(out):
    return out / "masks" / "c1" / "A1_masks.npy"


def post_roiset(client, sid, **body):
    return client.post(f"{API}/editor/{sid}/roiset",
                       json={"condition": "c1", "base_name": "A1", "kind": "cell", **body})


def post_import(client, sid, path, fp, mode="replace", **body):
    return client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(path), "mode": mode,
        "fingerprint": fp, **body})


def test_roiset_not_written_by_commit(tiny_project):
    client, sid, out = tiny_project
    mask = mask_file(out)
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    edited = make_mask()
    edited[edited == 2] = 0
    tmp = mask.with_name(f".{mask.name}.cq-4242-0123456789abcdef.tmp")
    with open(tmp, "wb") as f:
        np.save(f, edited)
    r = client.post(f"{API}/editor/{sid}/commit", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "tmp_name": tmp.name,
        "base_fingerprint": fp, "force": False})
    assert r.status_code == 200, r.text
    assert not [p for p in out.rglob("*") if p.suffix == ".zip" or p.name.endswith(".index.json")]


def test_roiset_endpoint_writes_beside_the_mask_and_is_a_noop_when_current(tiny_project):
    client, sid, out = tiny_project
    r = post_roiset(client, sid)
    assert r.status_code == 200, r.text
    body = r.json()
    zp = out / "masks" / "c1" / "A1_RoiSet.zip"
    assert body["roiset_path"] == str(zp) == get_prepare(client, sid, "c1", "A1")["roiset_path"]
    assert (body["n_cells"], body["lossy_ids"], body["written"]) == (3, [], True)
    labels, _ = rasterize_rois(load_roiset(zp), make_mask().shape)
    assert np.array_equal(labels, make_mask())
    stamp = zp.stat().st_mtime_ns
    assert post_roiset(client, sid).json()["n_cells"] == 3
    assert zp.stat().st_mtime_ns == stamp, "current: nothing rewritten"

    # The mask changes (as a commit would): the RoiSet is stale and is rewritten.
    m = make_mask()
    m[m == 3] = 0
    np.save(mask_file(out), m)
    again = post_roiset(client, sid).json()
    assert (again["n_cells"], again["reused"]) == (2, 2)


def test_roiset_endpoint_auto_skips_large_masks(tiny_project, monkeypatch):
    client, sid, out = tiny_project
    monkeypatch.setattr(roiset, "ROISET_AUTO_MAX_CELLS", 2)
    body = post_roiset(client, sid, auto=True).json()
    assert (body["written"], body["n_cells"]) == (False, 3)
    assert not (out / "masks" / "c1" / "A1_RoiSet.zip").exists()
    assert post_roiset(client, sid).json()["written"] is True     # on demand: any count


def test_roiset_endpoint_read_only_is_423(tiny_project_read_only):
    client, sid, out = tiny_project_read_only
    r = post_roiset(client, sid)
    assert r.status_code == 423, r.text
    assert not (out / "masks" / "c1" / "A1_RoiSet.zip").exists()


def test_roiset_endpoint_refuses_tracked_and_missing(tiny_project):
    client, sid, out = tiny_project
    assert post_roiset(client, sid, kind="tracked").status_code == 400
    assert client.post(f"{API}/editor/{sid}/roiset",
                       json={"condition": "c1", "base_name": "A2", "kind": "cell"}).status_code == 404


def roi_zip(tmp_path, entries, name="from fiji.zip"):
    z = tmp_path / "fiji dir" / name
    z.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(z, "w") as zf:
        for n, data in entries:
            zf.writestr(n, data)
    return z


def test_import_stages_replace_and_add(tiny_project, tmp_path):
    from cellquant import paths
    client, sid, out = tiny_project
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    before = mask_file(out).read_bytes()
    z = roi_zip(tmp_path, [("Cell_3.roi", TRACED), ("Cell_17.roi", RECT), ("l.roi", LINE)])
    r = post_import(client, sid, z, fp)
    assert r.status_code == 200, r.text
    body = r.json()
    staged = np.load(body["staged_path"])
    assert os.path.dirname(body["staged_path"]) == str(paths.staged_dir())
    assert (body["n_rois"], body["skipped"], body["overlapped"]) == (2, ["l: a straight line, not an area"], 0)
    assert set(np.unique(staged)) == {0, 3, 17}

    r = post_import(client, sid, z, fp, mode="add")
    staged = np.load(r.json()["staged_path"])
    m = make_mask()
    top = int(m.max())
    assert set(np.unique(staged)) == {0, 1, 2, 3, top + 3, top + 17}
    assert mask_file(out).read_bytes() == before, "nothing is written to the project"


def test_import_read_only_is_423(tiny_project_read_only, tmp_path):
    client, sid, out = tiny_project_read_only
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    r = post_import(client, sid, roi_zip(tmp_path, [("a.roi", RECT)]), fp)
    assert r.status_code == 423, r.text


def test_import_bad_files_are_400_and_stale_mask_is_409(tiny_project, tmp_path):
    client, sid, out = tiny_project
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    assert post_import(client, sid, tmp_path / "missing.zip", fp).status_code == 400
    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a zip at all")
    assert post_import(client, sid, junk, fp).status_code == 400
    assert post_import(client, sid, tmp_path / "x.txt", fp).status_code == 400
    assert post_import(client, sid, "relative.zip", fp).status_code == 400
    only_lines = roi_zip(tmp_path, [("l.roi", LINE)], "lines.zip")
    r = post_import(client, sid, only_lines, fp)
    assert r.status_code == 400 and "straight line" in r.json()["detail"]
    assert post_import(client, sid, only_lines, fp, kind="tracked").status_code == 400
    stale = {"size": fp["size"], "mtime_ns": fp["mtime_ns"] - 1}
    r = post_import(client, sid, roi_zip(tmp_path, [("a.roi", RECT)], "ok.zip"), stale)
    assert r.status_code == 409 and r.json()["current"] == fp


def post_import_new(client, sid, path, mode="replace", base_name="A2", **body):
    """An import into an image with no mask file yet: no fingerprint, the image's size."""
    return client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": base_name, "kind": "cell", "path": str(path), "mode": mode,
        "fingerprint": None, **body})


def test_import_into_an_image_without_a_mask_starts_from_an_empty_mask(tiny_project, tmp_path):
    client, sid, out = tiny_project
    prep = get_prepare(client, sid, "c1", "A2")
    assert prep["mask_exists"] is False
    size = {"width": prep["width"], "height": prep["height"]}
    z = roi_zip(tmp_path, [("Cell_3.roi", TRACED), ("Cell_17.roi", RECT)])
    for mode in ("replace", "add"):
        r = post_import_new(client, sid, z, mode, **size)
        assert r.status_code == 200, r.text
        body = r.json()
        staged = np.load(body["staged_path"])
        assert staged.shape == (prep["height"], prep["width"])
        assert set(np.unique(staged)) == {0, 3, 17}, mode
        assert body["overlapped"] == 0
    assert not (out / "masks" / "c1" / "A2_masks.npy").exists(), "nothing is written to the project"


def test_import_without_a_mask_needs_the_size_and_conflicts_when_a_mask_appeared(tiny_project, tmp_path):
    client, sid, out = tiny_project
    z = roi_zip(tmp_path, [("a.roi", RECT)])
    prep = get_prepare(client, sid, "c1", "A2")
    assert post_import_new(client, sid, z).status_code == 400, "no size"
    r = post_import_new(client, sid, z, width=prep["width"], height=0)
    assert r.status_code == 422
    # A mask file appeared since the editor opened the image: it is not overwritten blindly.
    np.save(out / "masks" / "c1" / "A2_masks.npy", make_mask())
    r = post_import_new(client, sid, z, width=prep["width"], height=prep["height"])
    assert r.status_code == 409 and r.json()["current"]["size"] > 0
    # A1 has a mask: an import without its fingerprint is a conflict too.
    r = post_import_new(client, sid, z, base_name="A1", width=prep["width"], height=prep["height"])
    assert r.status_code == 409
    assert post_import_new(client, sid, z, kind="tracked", width=8, height=8).status_code == 400
