"""ImageJ itself as the oracle for CellQuant's ROI files. Opt-in.

Runs only when ``CELLQUANT_FIJI_DIR`` names a Fiji folder (the one holding ``jars``
and ``java``); skipped otherwise. Uses Fiji's bundled JDK and ``ij-*.jar`` headless
(``ImageJOracle.java``, single-file source mode); no window is opened and nothing
is written into the Fiji folder. Everything else is in a temp dir whose path has a space.

1. ImageJ reads what CellQuant writes: every RoiSet entry and ``.roi`` goes through
   ``RoiDecoder`` exactly as ``RoiManager.openZip`` reads a zip; ImageJ's mask of each
   exact cell must be that cell's pixels, of each lossy cell its largest piece with
   holes filled; names, types and positions as written.
2. CellQuant reads what ImageJ writes: ``RoiEncoder`` writes every ROI kind (and ones
   that are not areas); ``load_roiset`` + ``rasterize`` must give ImageJ's own mask.

With ``CELLQUANT_IMAGEJ_ORACLE_UPDATE=1`` the run also refreshes ``fixtures/`` (small
files ImageJ wrote or read), which ``test_imagej_fixtures.py`` checks in the default suite.
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile

import numpy as np
import pytest
from scipy import ndimage as ndi

from cellquant.core.io.roi_export import create_imagej_roi_bytes, decode_roi_or_reason, load_roiset
from cellquant.editor.roi_import import rasterize
from cellquant.editor.roiset import encode_cell_roi, write_roiset
from tests.editor.imagej_oracle import oracle
from tests.editor.imagej_oracle.fixture_data import fixture_mask

FIJI = oracle.fiji_dir()
pytestmark = pytest.mark.skipif(FIJI is None, reason="set CELLQUANT_FIJI_DIR to a Fiji folder to check against ImageJ")

IJ_TRACED = 4          # ij.gui.Roi.TRACED_ROI (the in-memory type ImageJ gives a type-8 file)
IJ_COMPOSITE = 9


@pytest.fixture
def work(tmp_path):
    d = tmp_path / "imagej oracle"
    d.mkdir()
    return d


def expected_pixels(labels: np.ndarray, cid: int) -> tuple[set, bool]:
    """What the RoiSet promises for cell ``cid``: its pixels when exact, else its
    largest 4-connected piece with holes filled; and whether it is exact."""
    cell = labels == cid
    comps, k = ndi.label(cell)
    part = comps == (np.argmax(np.bincount(comps.ravel())[1:]) + 1) if k > 1 else cell
    filled = ndi.binary_fill_holes(part, structure=np.ones((3, 3), bool))
    exact = k == 1 and np.array_equal(filled, cell)
    return oracle.pixels_of(filled.astype(np.int32), 1), exact


def check_imagej_reads(records: list[dict], labels: np.ndarray) -> tuple[int, int]:
    ids = sorted(int(v) for v in np.unique(labels[labels > 0]))
    assert sorted(int(r["name"].split("_")[1]) for r in records) == ids
    exact_n = lossy_n = 0
    for r in records:
        cid = int(r["name"].split("_")[1])
        assert r["type"] == IJ_TRACED and r["entry"] == f"Cell_{cid}.roi" and r["position"] == [0, 0, 0, 0], r
        want, exact = expected_pixels(labels, cid)
        assert oracle.mask_pixels(r) == want, f"ImageJ's mask of Cell_{cid} (exact={exact})"
        exact_n += exact
        lossy_n += not exact
    return exact_n, lossy_n


def test_imagej_reads_the_roisets_cellquant_writes(work):
    # Every shape the tracer has a case for: 1-px and 2x1 cells, a U, a diagonal pinch,
    # a ring (lossy: hole), two fragments (lossy), noise cells, touching cells.
    labels = fixture_mask()
    mask_path = work / "cells_masks.npy"
    np.save(mask_path, labels)
    zp = work / "cells_RoiSet.zip"
    report = write_roiset(mask_path, zp)
    assert report.lossy_ids, "the fixture has lossy cells"
    oracle.run(FIJI, "read", str(work / "read.jsonl"), str(zp))
    records = oracle.read_jsonl(work / "read.jsonl")
    exact_n, lossy_n = check_imagej_reads(records, labels)
    assert lossy_n == len(report.lossy_ids) and exact_n == report.n_cells - lossy_n
    if os.environ.get("CELLQUANT_IMAGEJ_ORACLE_UPDATE") == "1":
        out = oracle.FIXTURES / "cellquant_written"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(zp, out / "cells_RoiSet.zip")
        slim = [{k: r[k] for k in ("entry", "type", "name", "bounds", "position", "mask")} for r in records]
        (out / "imagej_read.json").write_text(json.dumps({"imagej": oracle.ij_version(FIJI), "rois": slim}), encoding="utf-8")


def test_imagej_reads_subpixel_huge_and_long_rois(work):
    cases = {}
    # Coordinates beyond 32767 (sub-pixel floats).
    big = np.zeros((10, 40020), np.int32)
    big[2:6, 39990:39998] = 1
    cases["beyond 32767"] = (big, 1)
    # More than 65535 vertices: a comb.
    comb = np.zeros((4, 70004), np.int32)
    comb[1, 2:70003:2] = 1
    comb[2, 2:70003] = 1
    cases["70k vertices"] = (comb, 1)
    files = []
    for name, (labels, cid) in cases.items():
        (rows, cols), = ndi.find_objects((labels == cid).astype(np.int32))[:1]
        data, exact = encode_cell_roi(labels[rows, cols] == cid, rows.start, cols.start, f"Cell_{cid}")
        assert exact
        p = work / f"{name}.roi"
        p.write_bytes(data)
        files.append((p, labels, cid))
    oracle.run(FIJI, "read", str(work / "read.jsonl"), *[str(p) for p, _l, _c in files])
    records = {r["file"]: r for r in oracle.read_jsonl(work / "read.jsonl")}
    for p, labels, cid in files:
        r = records[p.name]
        assert r["type"] == IJ_TRACED and r["name"] == f"Cell_{cid}", r["file"]
        assert oracle.mask_pixels(r) == oracle.pixels_of(labels, cid), r["file"]
    assert records["beyond 32767.roi"]["subpixel"] is True
    assert records["70k vertices.roi"]["n"] > 65535


@pytest.mark.slow
def test_imagej_reads_the_zip64_roiset(work):
    m = np.zeros((520, 520), np.int32)
    m[::2, ::2] = np.arange(1, 260 * 260 + 1).reshape(260, 260)      # 67 600 one-pixel cells
    np.save(work / "many_masks.npy", m)
    zp = work / "many_RoiSet.zip"
    write_roiset(work / "many_masks.npy", zp)
    with zipfile.ZipFile(zp) as zf:
        assert len(zf.namelist()) == 67600
    oracle.run(FIJI, "read", str(work / "read.jsonl"), str(zp))
    records = oracle.read_jsonl(work / "read.jsonl")
    assert len(records) == 67600, "ImageJ's ZipInputStream read every entry"
    for r in records[::997]:
        cid = int(r["name"].split("_")[1])
        assert oracle.mask_pixels(r) == oracle.pixels_of(m, cid)


def test_imagej_reads_the_export_screens_rois(work):
    contour = np.array([[10., 20.], [10., 25.], [14., 25.], [16., 21.]])  # (y, x)
    p = work / "export.roi"
    p.write_bytes(create_imagej_roi_bytes(contour))
    oracle.run(FIJI, "read", str(work / "read.jsonl"), str(p))
    r, = oracle.read_jsonl(work / "read.jsonl")
    assert list(zip(r["xs"], r["ys"])) == [(20.0, 10.0), (25.0, 10.0), (25.0, 14.0), (21.0, 16.0)]


def compare_with_imagej(records: list[dict], folder) -> list[str]:
    """Rasterise each ImageJ-written .roi with CellQuant; return the mismatches."""
    bad = []
    for r in records:
        data = (folder / r["file"]).read_bytes()
        try:
            shape = decode_roi_or_reason(data)
        except ValueError:
            if r.get("area"):
                bad.append(f"{r['name']}: skipped but ImageJ says it is an area")
            continue
        if not r.get("area"):
            bad.append(f"{r['name']}: read as an area but ImageJ says it is not")
            continue
        x, y, w, h = r["bounds"]
        res = rasterize([(r["name"], shape)], (y + h + 2, x + w + 2))
        got = oracle.pixels_of(res.labels, int(res.labels.max())) if res.labels.max() else set()
        want = oracle.mask_pixels(r)
        if got != want or shape.name != r["name"]:
            bad.append(f"{r['name']}: missing {len(want - got)}, extra {len(got - want)}, name {shape.name!r}")
    return bad


def test_cellquant_reads_what_imagej_writes(work):
    out = work / "written by imagej"
    oracle.run(FIJI, "write", str(out), str(work / "written.jsonl"))
    records = oracle.read_jsonl(work / "written.jsonl")
    singles = [r for r in records if not r["file"].endswith(".zip")]
    assert len(singles) > 70
    assert compare_with_imagej(singles, out) == []
    # The RoiSet ImageJ wrote: the same ROIs, by name, through load_roiset.
    skipped: list[str] = []
    loaded = dict(load_roiset(out / "ImageJ RoiSet.zip", skipped))
    areas = {r["name"] for r in singles if r.get("area")}
    assert set(loaded) == areas
    assert sorted(s.split(":")[0] for s in skipped) == sorted(r["name"] for r in singles if not r.get("area"))
    composite = [r for r in singles if r["type"] == IJ_COMPOSITE]
    assert {"composite with a hole", "composite in two parts", "composite overlapping squares"} <= {r["name"] for r in composite}
    if os.environ.get("CELLQUANT_IMAGEJ_ORACLE_UPDATE") == "1":
        dest = oracle.FIXTURES / "imagej_written"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "ImageJ RoiSet.zip", dest / "ImageJ RoiSet.zip")
        slim = [{k: r.get(k) for k in ("entry", "type", "name", "bounds", "position", "area", "mask")}
                for r in records if r["file"].endswith(".zip")]
        (dest / "imagej_masks.json").write_text(json.dumps({"imagej": oracle.ij_version(FIJI), "rois": slim}), encoding="utf-8")


def compare_fuzz(records: list[dict], zip_path) -> tuple[int, list[str]]:
    """Rasterise every ROI of ImageJ's fuzz RoiSet with CellQuant: (areas checked, mismatches)."""
    skipped: list[str] = []
    loaded = dict(load_roiset(zip_path, skipped))
    assert skipped == []
    bad, n = [], 0
    for r in records:
        assert r["area"], r["name"]
        x, y, w, h = r["bounds"]
        assert x >= 0 and y >= 0, r["name"]
        res = rasterize([(r["name"], loaded[r["name"]])], (y + h + 2, x + w + 2))
        got = oracle.pixels_of(res.labels, int(res.labels.max())) if res.labels.max() else set()
        want = oracle.mask_pixels(r)
        n += 1
        if got != want:
            bad.append(f"{r['name']}: missing {len(want - got)}, extra {len(got - want)}")
    return n, bad


def test_cellquant_rasterises_random_imagej_rois_as_imagej_does(work):
    # 6000 seeded random ROIs, 1000 of each area kind (integer, quarter-pixel and arbitrary
    # float vertices; composites of random polygons by xor / or / not): many exact ties
    # with pixel centres, and edges within 1e-8 px of one (ImageJ's PolygonFiller epsilon).
    oracle.run(FIJI, "fuzz", str(work), str(work / "fuzz.jsonl"), "7", "6000")
    records = oracle.read_jsonl(work / "fuzz.jsonl")
    n, bad = compare_fuzz(records, work / "fuzz RoiSet.zip")
    assert n == 6000 and bad == [], bad[:20]
    if os.environ.get("CELLQUANT_IMAGEJ_ORACLE_UPDATE") == "1":
        # The ROIs of this run where a pixel centre lies within 1e-8 px of an edge (found by
        # rasterising without ImageJ's epsilon): kept, as ImageJ wrote them, with ImageJ's masks.
        by_name = {r["name"]: r for r in records}
        dest = oracle.FIXTURES / "imagej_fuzz"
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(work / "fuzz RoiSet.zip") as src, zipfile.ZipFile(dest / "ties RoiSet.zip", "w") as out:
            for name in oracle.EPSILON_TIES:
                out.writestr(f"{name}.roi", src.read(f"{name}.roi"))
        ties = [{"name": n, "bounds": by_name[n]["bounds"], "mask_sha1": oracle.mask_digest(oracle.mask_pixels(by_name[n]))}
                for n in oracle.EPSILON_TIES]
        (dest / "ties_masks.json").write_text(json.dumps({"imagej": oracle.ij_version(FIJI), "seed": 7, "rois": ties}),
                                              encoding="utf-8")
        small = work / "fixture"
        oracle.run(FIJI, "fuzz", str(small), str(work / "fixture.jsonl"),
                   str(oracle.FUZZ_FIXTURE_SEED), str(oracle.FUZZ_FIXTURE_N))
        dest = oracle.FIXTURES / "imagej_fuzz"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(small / "fuzz RoiSet.zip", dest / "fuzz RoiSet.zip")
        slim = [{"name": r["name"], "bounds": r["bounds"], "mask_sha1": oracle.mask_digest(oracle.mask_pixels(r))}
                for r in oracle.read_jsonl(work / "fixture.jsonl")]
        (dest / "imagej_masks.json").write_text(json.dumps({"imagej": oracle.ij_version(FIJI), "seed": oracle.FUZZ_FIXTURE_SEED,
                                                            "rois": slim}), encoding="utf-8")
