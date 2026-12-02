"""ImageJ ROI decoding, RoiSet writing and ROI import.

The decoder fixtures are built byte by byte from ImageJ's RoiDecoder offsets
(header 64 bytes, big-endian; type byte at 6, bounds shorts at 8..14, n at 16,
x/y floats at 18..30, shape size int at 36, options short at 50, coordinates at
64: all x then all y), independently of the encoder under test.
"""
import json
import struct
import time
import zipfile

import numpy as np
import pytest
from scipy import ndimage as ndi

from cellquant.core.io.roi_export import RoiShape, decode_roi, load_roiset
from cellquant.editor.roi_import import import_rois, rasterize_rois
from cellquant.editor.roiset import (
    encode_cell_roi, index_path, previous_report, write_roiset)
from tests.editor.conftest import API, get_prepare, make_mask


# ── hand-built ROI bytes ──────────────────────────────────────────────────


def header(rtype, top, left, bottom, right, n=0, *, version=227, options=0, shape_size=0,
           box=None):
    h = bytearray(64)
    h[0:4] = b"Iout"
    struct.pack_into(">h", h, 4, version)
    h[6] = rtype
    struct.pack_into(">hhhh", h, 8, *(_s16(v) for v in (top, left, bottom, right)))
    struct.pack_into(">H", h, 16, n)
    if box:
        struct.pack_into(">ffff", h, 18, *box)
    struct.pack_into(">i", h, 36, shape_size)
    struct.pack_into(">h", h, 50, options)
    return h


def _s16(v):
    return v - 65536 if v > 32767 else v


def int_coords(xs, ys):
    return struct.pack(f">{len(xs)}h", *xs) + struct.pack(f">{len(ys)}h", *ys)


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


POLY = polygon_bytes(0, [(10, 20), (30, 20), (30, 40), (10, 40)], left=10, top=20)
TRACED = polygon_bytes(8, [(2, 2), (5, 2), (5, 4), (3, 4), (3, 5), (2, 5)], left=2, top=2)
FREEHAND_SUBPIXEL = polygon_bytes(
    7, [(1, 1), (4, 1), (4, 4)], left=1, top=1, sub=[(1.5, 1.25), (4.5, 1.25), (4.5, 4.75)])
RECT = bytes(header(1, 7, 3, 12, 9))                     # x 3..9, y 7..12
OVAL = bytes(header(2, 0, 0, 10, 20))
LINE = bytes(header(3, 0, 0, 5, 5, box=(0, 0, 5, 5)))
POINT = bytes(header(10 + 1, 0, 0, 0, 0))                # type 11
# outer square 0..12 and an inner square 4..8, as one composite path
_PATH = [0, 0, 0, 1, 12, 0, 1, 12, 12, 1, 0, 12, 4,
         0, 4, 4, 1, 8, 4, 1, 8, 8, 1, 4, 8, 4]
COMPOSITE_HOLE = bytes(header(1, 0, 0, 12, 12, shape_size=len(_PATH))) + struct.pack(
    f">{len(_PATH)}f", *_PATH)


def test_decode_each_roi_type():
    kinds = [decode_roi(b).kind for b in
             (POLY, FREEHAND_SUBPIXEL, TRACED, RECT, OVAL, COMPOSITE_HOLE)]
    assert kinds == ["polygon", "freehand", "traced", "rect", "oval", "composite"]
    assert decode_roi(LINE) is None
    assert decode_roi(POINT) is None


def test_decode_geometry():
    assert decode_roi(POLY).polygons[0].tolist() == [[10, 20], [30, 20], [30, 40], [10, 40]]
    assert decode_roi(TRACED).polygons[0].tolist() == [[2, 2], [5, 2], [5, 4], [3, 4], [3, 5], [2, 5]]
    assert decode_roi(FREEHAND_SUBPIXEL).polygons[0].tolist() == [[1.5, 1.25], [4.5, 1.25], [4.5, 4.75]]
    assert decode_roi(RECT).rect == (3.0, 7.0, 6.0, 5.0)
    assert decode_roi(OVAL).oval == (0.0, 0.0, 20.0, 10.0)
    comp = decode_roi(COMPOSITE_HOLE)
    assert [p.shape for p in comp.polygons] == [(4, 2), (4, 2)]


def test_decode_subpixel_rect():
    data = bytes(header(1, 0, 0, 0, 0, options=128, version=228, box=(1.5, 2.5, 3.25, 4.75)))
    assert decode_roi(data).rect == (1.5, 2.5, 3.25, 4.75)


def test_decode_bounds_above_32767_are_unsigned():
    pts = [(40000, 5), (40010, 5), (40010, 9), (40000, 9)]
    shape = decode_roi(polygon_bytes(0, pts, left=40000, top=5))
    assert shape.polygons[0][:, 0].tolist() == [40000, 40010, 40010, 40000]


def test_decode_composite_relative_to_bounds_is_shifted():
    path = [0, 0, 0, 1, 4, 0, 1, 4, 4, 1, 0, 4, 4]
    data = bytes(header(1, 10, 20, 14, 24, shape_size=len(path))) + struct.pack(f">{len(path)}f", *path)
    assert decode_roi(data).polygons[0].min(axis=0).tolist() == [20, 10]


def test_decode_curves_are_flattened_and_truncation_is_none():
    quad = [0, 0, 0, 2, 5, 0, 5, 5, 4]          # MOVETO, QUADTO, close
    shape = decode_roi(bytes(header(1, 0, 0, 5, 5, shape_size=len(quad))) + struct.pack(f">{len(quad)}f", *quad))
    assert shape.kind == "composite" and len(shape.polygons[0]) == 9
    assert decode_roi(POLY[:70]) is None


def test_decode_rejects_non_roi():
    with pytest.raises(ValueError):
        decode_roi(b"PK\x03\x04" + bytes(100))
    with pytest.raises(ValueError):
        decode_roi(b"Iout")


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
    assert skipped == ["line"]
    single = tmp_path / "one.roi"
    single.write_bytes(TRACED)
    assert [(n, s.kind) for n, s in load_roiset(single)] == [("one", "traced")]
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(ValueError):
        load_roiset(tmp_path / "bad.zip")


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
    # a square from (1.5, 1.5) to (4.5, 4.5): centres 1.5, 2.5, 3.5 are in, 4.5 is not -> pixels 1..3
    sq = np.array([[1.5, 1.5], [4.5, 1.5], [4.5, 4.5], [1.5, 4.5]])
    labels, _ = raster(("s", RoiShape("polygon", [sq])), shape=(8, 8))
    assert np.argwhere(labels == 1).min(axis=0).tolist() == [1, 1]
    assert (labels == 1).sum() == 9


def test_import_keeps_cell_ids_from_names():
    shapes = [("Cell_17", decode_roi(TRACED)), ("Cell_003", decode_roi(RECT))]
    labels, _ = rasterize_rois(shapes, (20, 20))
    assert set(np.unique(labels)) == {0, 3, 17}


def test_import_numbers_rois_in_order_when_names_are_not_cell_ids():
    for names in (["a", "b"], ["Cell_1", "Cell_1"], ["Cell_0", "Cell_2"], ["Cell_5", "x"]):
        labels, _ = rasterize_rois(list(zip(names, [decode_roi(TRACED), decode_roi(RECT)])), (20, 20))
        assert set(np.unique(labels)) == {0, 1, 2}, names


def test_later_roi_wins_an_overlap_and_empty_rois_are_listed():
    a = decode_roi(RECT)                                     # x 3..9, y 7..12
    b = decode_roi(bytes(header(1, 9, 5, 14, 12)))           # x 5..12, y 9..14
    far = decode_roi(bytes(header(1, 100, 100, 110, 110)))   # outside a 20x20 image
    labels, empty = rasterize_rois([("p", a), ("q", b), ("far", far)], (20, 20))
    assert labels[10, 6] == 2 and labels[8, 4] == 1
    assert empty == ["far"]


def test_import_rois_counts_and_skips(tmp_path):
    z = tmp_path / "my rois.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("Cell_4.roi", TRACED)
        zf.writestr("l.roi", LINE)
        zf.writestr("Cell_9.roi", bytes(header(1, 100, 100, 110, 110)))
    r = import_rois(z, (20, 20))
    assert r.n_rois == 1 and sorted(r.skipped) == ["Cell_9", "l"]
    assert set(np.unique(r.labels)) == {0, 4}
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


def test_encoded_roi_is_a_traced_roi_with_corner_vertices():
    crop = np.ones((3, 2), bool)
    data, exact = encode_cell_roi(crop, top=10, left=20, name="Cell_1")
    assert exact and data[:4] == b"Iout" and data[6] == 8
    shape = decode_roi(data)
    assert shape.kind == "traced"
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
    assert struct.unpack_from(">i", big, 60)[0] > 64          # header2 present, holds the name
    assert "Cell_1".encode("utf-16-be") in big
    labels, _ = rasterize_rois(load_roiset(zp), m.shape)
    assert np.array_equal(labels, m)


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


def test_zip_is_valid_stored_with_sizes_in_local_headers(tmp_path):
    # Java's ZipInputStream (ImageJ) rejects stored entries that use data descriptors.
    mp, zp = save_mask(tmp_path, make_cells(4))
    write_roiset(mp, zp)
    with zipfile.ZipFile(zp) as zf:
        assert zf.testzip() is None
        assert zf.namelist() == ["Cell_1.roi", "Cell_2.roi", "Cell_3.roi", "Cell_4.roi"]
        assert all(i.compress_type == zipfile.ZIP_STORED and not i.flag_bits & 0x08
                   for i in zf.infolist())
    raw = zp.read_bytes()
    assert raw[:4] == b"PK\x03\x04" and struct.unpack_from("<I", raw, 18)[0] > 0   # csize in local header


@pytest.mark.slow
def test_more_than_65535_cells_use_zip64_and_read_back(tmp_path):
    m = np.zeros((520, 520), np.int32)
    m[::2, ::2] = np.arange(1, 260 * 260 + 1).reshape(260, 260)      # 67 600 one-pixel cells
    mp, zp = save_mask(tmp_path, m)
    report = write_roiset(mp, zp)
    assert report.n_cells == 67600 and report.lossy_ids == []
    with zipfile.ZipFile(zp) as zf:
        assert len(zf.namelist()) == 67600
        assert decode_roi(zf.read("Cell_67600.roi")).polygons[0].min(axis=0).tolist() == [518, 518]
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


def test_previous_report_needs_the_same_fingerprint(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(3))
    assert previous_report(zp, {"size": 1}) is None
    report = write_roiset(mp, zp, fingerprint={"size": 1})
    assert previous_report(zp, {"size": 1}) == report
    assert previous_report(zp, {"size": 2}) is None
    assert previous_report(zp, None) is None
    zp.unlink()
    assert previous_report(zp, {"size": 1}) is None


def test_write_leaves_no_temp_files_and_replaces_atomically(tmp_path):
    mp, zp = save_mask(tmp_path, make_cells(3))
    write_roiset(mp, zp)
    write_roiset(mp, zp)
    assert sorted(p.name for p in zp.parent.iterdir()) == [
        "RoiSet.zip", "RoiSet.zip.index.json", "cells_masks.npy"]


def test_empty_mask_writes_an_empty_roiset(tmp_path):
    mp, zp = save_mask(tmp_path, np.zeros((5, 5), np.int32))
    report = write_roiset(mp, zp)
    assert (report.n_cells, report.lossy_ids) == (0, [])
    assert load_roiset(zp) == []


def test_roiset_not_written_by_commit(tiny_project):
    client, sid, out = tiny_project
    mask = out / "masks" / "c1" / "A1_masks.npy"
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


@pytest.mark.slow
def test_roiset_perf_100k_cells(tmp_path):
    n_side = 316                                   # 316 * 316 = 99 856 cells + a few
    size = 16384
    labels = np.zeros((size, size), np.int32)
    step = size // n_side                          # 51 px pitch
    ids = np.arange(1, n_side * n_side + 1, dtype=np.int32).reshape(n_side, n_side)
    block = np.repeat(np.repeat(ids, step, axis=0), step, axis=1)
    inner = np.zeros((step, step), bool)
    inner[10:40, 10:40] = True                     # 30x30 squares with a margin
    tile = np.tile(inner, (n_side, n_side))
    labels[:n_side * step, :n_side * step] = np.where(tile, block, 0)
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
    assert t_first < 60 and t_second < 10, (t_first, t_second)
