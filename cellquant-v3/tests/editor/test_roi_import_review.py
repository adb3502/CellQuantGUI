"""Final-review fixes of the ImageJ import (I-IJ1, I-IJ2, residuals a, b, d).

- I-IJ1: ROIs ImageJ draws from more than their points (spline fit, rounded
  corners) and ROIs tied to another plane of a stack are never imported as
  something else: skipped with a reason, counted, and said before anything applies.
  Checked on ROIs written by real ImageJ 1.54p (fixtures/imagej_attributes, made
  headless with ``ImageJOracle.java attributes``) and by roifile.
- I-IJ2: bringing CellQuant's own RoiSet back leaves the cells it did not touch
  exactly as they are (holes, fragments, ids); only changed and new ROIs alter the mask.
- (a) an import holds one decoded ROI at a time; (b) a hostile sidecar never
  blocks RoiSet writes; (d) temp files of a cut-off write are swept on the next open.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import struct
import time
import tracemalloc
import zipfile

import numpy as np
import pytest

from cellquant.core.io.roi_export import decode_roi_or_reason, load_roiset
from cellquant.editor import roiset
from cellquant.editor.roi_import import plan_import
from cellquant.editor.roiset import cell_geometries, index_path, sweep_temp_files, write_roiset
from tests.editor.conftest import API, get_prepare, make_mask
from tests.editor.imagej_oracle import oracle

roifile = pytest.importorskip("roifile")

ATTR = oracle.FIXTURES / "imagej_attributes"


def lossy_mask() -> np.ndarray:
    """Cells CellQuant's RoiSet writes as lossy (a ring with a hole; one id in two
    pieces) beside plain ones."""
    m = np.zeros((80, 120), np.uint16)
    m[5:25, 5:25] = 7
    m[10:20, 10:20] = 0                    # a hole
    m[5:15, 40:50] = 9
    m[30:40, 40:50] = 9                    # a second piece of cell 9
    m[50:70, 70:100] = 12
    m[45:60, 5:30] = 3
    return m


def write_own_roiset(tmp_path, mask):
    d = tmp_path / "plate 1_output" / "masks" / "c1"
    d.mkdir(parents=True)
    mp = d / "A1_masks.npy"
    np.save(mp, mask)
    zp = d / "A1_RoiSet.zip"
    report = write_roiset(mp, zp)
    return mp, zp, report


# ── I-IJ2: CellQuant's own RoiSet comes back ──────────────────────────────


@pytest.mark.parametrize("mode", ["replace", "add"])
def test_own_roiset_back_unchanged_changes_nothing(tmp_path, mode):
    mask = lossy_mask()
    _mp, zp, report = write_own_roiset(tmp_path, mask)
    assert sorted(report.lossy_ids) == [7, 9]
    plan = plan_import(zp, mask, mode, cell_geometries(zp, None))
    assert np.array_equal(plan.labels, mask), "the hole and the second piece stay, no new ids"
    assert plan.labels.dtype == mask.dtype
    assert sorted(plan.unchanged) == ["Cell_12", "Cell_3", "Cell_7", "Cell_9"]
    assert (plan.changed, plan.new, plan.removed, plan.losing, plan.skipped) == ([], [], [], [], [])


def _resaved_by_fiji(zp, out, edit=None, drop=(), add=()):
    """The RoiSet as Fiji's ROI Manager saves it again: every ROI re-encoded by
    roifile (another implementation of ImageJ's encoder), ``edit`` applied to one
    ROI's points, ``drop`` left out, ``add`` appended."""
    rois = []
    for r in roifile.roiread(zp):
        if r.name in drop:
            continue
        if edit and r.name == edit[0]:
            pts = r.coordinates() + np.array(edit[1])
            r = roifile.ImagejRoi.frompoints(pts, name=r.name)
        rois.append(r)
    rois.extend(add)
    out.parent.mkdir(parents=True, exist_ok=True)
    roifile.roiwrite(out, rois)
    return out


def test_only_changed_and_new_rois_alter_the_mask(tmp_path):
    mask = lossy_mask()
    _mp, zp, _ = write_own_roiset(tmp_path, mask)
    square = roifile.ImagejRoi.frompoints(np.array([[100, 5], [115, 5], [115, 20], [100, 20]]), name="new one")
    back = _resaved_by_fiji(zp, tmp_path / "from fiji" / "RoiSet.zip", edit=("Cell_12", (0, 5)), add=[square])
    plan = plan_import(back, mask, "replace", cell_geometries(zp, None))
    assert sorted(plan.unchanged) == ["Cell_3", "Cell_7", "Cell_9"]
    assert plan.changed == ["Cell_12"] and plan.new == ["new one"]
    out = plan.labels
    for cid in (3, 7, 9):                     # untouched cells exactly as they were (ring, two pieces)
        assert np.array_equal(out == cid, mask == cid), cid
    assert (out == 12).sum() == (mask == 12).sum() and out[69, 80] == 12 and out[50, 80] == 0   # moved down 5 px
    assert set(np.unique(out[5:20, 100:115])) == {13}, "a new cell gets the next id"
    assert plan.removed == [] and plan.losing == [12]


def test_replace_reports_removed_and_losing_cells_add_keeps_them(tmp_path):
    mask = lossy_mask()
    _mp, zp, _ = write_own_roiset(tmp_path, mask)
    back = _resaved_by_fiji(zp, tmp_path / "from fiji" / "RoiSet.zip", drop=("Cell_3",))
    plan = plan_import(back, mask, "replace", cell_geometries(zp, None))
    assert plan.removed == [3] and plan.losing == [3] and not (plan.labels == 3).any()
    add = plan_import(back, mask, "add", cell_geometries(zp, None))
    assert np.array_equal(add.labels, mask) and add.removed == [] and add.losing == []


def test_without_the_sidecar_cell_rois_are_redrawn_under_their_ids_never_new_ids(tmp_path):
    mask = lossy_mask()
    _mp, zp, _ = write_own_roiset(tmp_path, mask)
    plan = plan_import(zp, mask, "add", {})
    assert sorted(plan.changed) == ["Cell_12", "Cell_3", "Cell_7", "Cell_9"] and plan.new == []
    assert set(np.unique(plan.labels)) == {0, 3, 7, 9, 12}, "add never lays a second copy under new ids"
    assert sorted(plan.losing) == [9], "the cell in two pieces loses its smaller piece, and is reported"


def test_sidecar_records_geometry_and_old_sidecars_still_reuse(tmp_path):
    mask = lossy_mask()
    mp, zp, _ = write_own_roiset(tmp_path, mask)
    idx = json.loads(index_path(zp).read_text(encoding="utf-8"))
    assert idx["version"] == 3 and all(isinstance(c["geom"], str) for c in idx["cells"].values())
    # A version-2 sidecar (no geom): its entries are reused and the geometry added.
    idx["version"] = 2
    for c in idx["cells"].values():
        del c["geom"]
    index_path(zp).write_text(json.dumps(idx), encoding="utf-8")
    m2 = mask.copy()
    m2[m2 == 3] = 0
    np.save(mp, m2)
    report = write_roiset(mp, zp)
    assert report.reused == 3
    assert set(cell_geometries(zp, None)) == {7, 9, 12}


# ── I-IJ1: attributes ImageJ draws from, and planes ───────────────────────


def _ij_records():
    return {r["name"]: r for r in oracle.read_jsonl(ATTR / "read.jsonl")}


def test_imagej_attribute_rois_are_skipped_or_drawn_as_imagej_does(tmp_path):
    zp = tmp_path / "from imagej" / "attributes RoiSet.zip"
    zp.parent.mkdir()
    shutil.copyfile(ATTR / "attributes RoiSet.zip", zp)
    plan = plan_import(zp, np.zeros((120, 200), np.int32), "replace")
    why = {s.split(": ", 1)[0]: s.split(": ", 1)[1] for s in plan.skipped}
    assert set(why) == {"spline fitted", "rounded rectangle", "on slice 3", "on channel 2", "on z 2", "on frame 5"}
    assert "spline-fitted" in why["spline fitted"] and "rounded rectangle" in why["rounded rectangle"]
    assert "slice 3" in why["on slice 3"] and "channel 2" in why["on channel 2"]
    assert "slice 2" in why["on z 2"] and "frame 5" in why["on frame 5"]
    assert plan.off_plane == 4
    assert sorted(plan.new) == ["on every plane", "on slice 1", "on the first plane", "rotated rectangle"]
    # What is drawn is ImageJ's own mask of it.
    ij = _ij_records()
    for k, name in enumerate(plan.new):
        got = oracle.pixels_of(plan.labels, int(plan.labels[[*oracle.mask_pixels(ij[name])][0]]))
        assert got == oracle.mask_pixels(ij[name]), name


def test_imagej_file_fields_are_read_where_imagej_writes_them():
    with zipfile.ZipFile(ATTR / "attributes RoiSet.zip") as zf:
        planes = {}
        for info in zf.infolist():
            data = zf.read(info)
            try:
                s = decode_roi_or_reason(data)
            except ValueError as exc:
                planes[info.filename[:-4]] = str(exc)
                continue
            planes[info.filename[:-4]] = (s.position, s.c, s.z, s.t)
    ij = _ij_records()
    for name in ("on slice 3", "on slice 1", "on channel 2", "on z 2", "on frame 5", "on the first plane", "on every plane"):
        p, c, z, t = ij[name]["position"]
        # ImageJ reports a plain stack's slice as both position and z.
        assert planes[name] == (p, c, z if c else 0, t), (name, planes[name], ij[name]["position"])


@pytest.mark.parametrize("make, why", [
    (lambda: roifile.ImagejRoi.frompoints(np.array([[1, 1], [20, 2], [18, 20], [2, 15]]), name="s"), "spline"),
    (lambda: roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, version=228, top=1, left=1, bottom=20, right=30,
                               rounded_rect_arc_size=6, name="s"), "rounded"),
    (lambda: roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, version=228, top=1, left=1, bottom=20, right=30,
                               position=4, name="s"), "slice 4"),
    (lambda: roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, version=228, top=1, left=1, bottom=20, right=30,
                               c_position=1, z_position=1, t_position=3, name="s"), "frame 3"),
])
def test_roifile_written_attributes_are_never_imported_silently(tmp_path, make, why):
    roi = make()
    if why == "spline":
        roi.options |= roifile.ROI_OPTIONS.SPLINE_FIT
    p = tmp_path / "s.roi"
    roi.tofile(p)
    skipped: list[str] = []
    plan_skipped = None
    try:
        plan = plan_import(p, np.zeros((40, 40), np.int32), "replace")
        plan_skipped = plan.skipped
    except ValueError:
        pass
    reasons = plan_skipped if plan_skipped is not None else skipped
    assert any(why in r for r in reasons), reasons


# ── (a) memory: one decoded ROI at a time ─────────────────────────────────


def _big_polygon_entry(n: int) -> bytes:
    h = bytearray(64)
    h[0:4] = b"Iout"
    struct.pack_into(">h", h, 4, 228)
    h[6] = 0                                   # polygon
    struct.pack_into(">i", h, 18, n)           # count in the int at 18 (more than 65535)
    return bytes(h) + bytes(4 * n)             # all-zero coordinates: a polygon with no area


def test_an_import_never_holds_every_decoded_roi(tmp_path):
    """A ~100 kB zip of six ROIs of 4 M points each (16 MB apiece): one ROI's
    worth of memory at a time, nothing kept after the import."""
    n = (16 << 20) // 4 - 64
    zp = tmp_path / "bomb RoiSet.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(6):
            zf.writestr(f"big {i}.roi", _big_polygon_entry(n))
    assert zp.stat().st_size < 200_000
    tracemalloc.start()
    try:
        plan = plan_import(zp, np.zeros((64, 64), np.int32), "replace")
    except ValueError:
        plan = None
    finally:
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    del plan
    # One entry: 16 MB of bytes and 64 MB of float points; six held at once would be ~500 MB.
    assert peak < 160 << 20, f"peak {peak >> 20} MB"
    assert current < 16 << 20, f"{current >> 20} MB retained"


def test_a_zip_bomb_is_read_only_until_it_shows_itself(tmp_path):
    """The final review's probe, scaled: a few hundred kB of zip that would expand
    to 1 GB. Reading stops once 64 MB have come out at over 100x the compressed
    bytes, and the rest is reported, not read."""
    n = (16 << 20) // 4 - 64
    zp = tmp_path / "bomb RoiSet.zip"
    entry = _big_polygon_entry(n)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(64):                     # 64 x 16 MB = 1 GB expanded
            zf.writestr(f"big {i}.roi", entry)
    assert zp.stat().st_size < 2_500_000
    skipped: list[str] = []
    t0 = time.perf_counter()
    rois = load_roiset(zp, skipped)
    elapsed = time.perf_counter() - t0
    # Five entries (80 MB) are read before the ratio is checked against 64 MB.
    stop = [s for s in skipped if "ROIs not read: the file expands" in s]
    assert stop == ["59 ROIs not read: the file expands to more than 100 times its size "
                    "in the zip (a damaged or hostile file)"], skipped
    assert len(rois) + len(skipped) - 1 == 5
    assert elapsed < 20, elapsed


def test_an_ordinary_roiset_is_never_taken_for_a_zip_bomb(tmp_path):
    """CellQuant's own RoiSet of many cells deflates a few times, never 100x."""
    m = np.zeros((600, 600), np.uint16)
    k = 0
    for y in range(0, 600, 12):
        for x in range(0, 600, 12):
            k += 1
            m[y + 1:y + 10, x + 1:x + 10 - (k % 4)] = k
    _, zp, _ = write_own_roiset(tmp_path, m)
    skipped: list[str] = []
    rois = load_roiset(zp, skipped)
    assert skipped == []
    assert len(rois) == k


# ── (b) a sidecar that cannot be read never blocks RoiSet writes ──────────


@pytest.mark.parametrize("plant", ["deep", "garbage", "folder", "huge-cells"])
def test_a_hostile_sidecar_is_set_aside_and_a_fresh_one_written(tmp_path, plant):
    mask = lossy_mask()
    mp, zp, _ = write_own_roiset(tmp_path, mask)
    side = index_path(zp)
    side.unlink()
    if plant == "deep":
        side.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    elif plant == "garbage":
        side.write_bytes(b"\xff\xfe not json")
    elif plant == "folder":
        side.mkdir()
        (side / "inside").write_text("x", encoding="utf-8")
    else:
        side.write_text(json.dumps({"version": 3, "cells": [1, 2, 3]}), encoding="utf-8")
    np.save(mp, mask[::-1].copy())             # the mask changed: the RoiSet must be rewritten
    report = write_roiset(mp, zp)
    assert report.n_cells == 4
    fresh = json.loads(side.read_text(encoding="utf-8"))
    assert fresh["version"] == 3 and len(fresh["cells"]) == 4
    aside = [p for p in side.parent.iterdir() if p.name.startswith(side.name + ".bad-")]
    assert len(aside) == 1
    if plant == "folder":
        assert (aside[0] / "inside").read_text(encoding="utf-8") == "x", "set aside, never emptied"


# ── (d) temp files a cut-off write left ───────────────────────────────────


def test_temp_files_of_a_cut_off_write_are_swept_only_ours_never_through_links(tmp_path):
    d = tmp_path / "masks" / "c1"
    d.mkdir(parents=True)
    zp = d / "A1_RoiSet.zip"
    ours = [d / "A1_RoiSet.zip.tmp-4242-0123456789abcdef", d / "A1_RoiSet.zip.index.json.tmp-7-fedcba9876543210"]
    young = d / "A1_RoiSet.zip.tmp-4243-0123456789abcdef"
    others = [d / "A1_RoiSet.zip.tmp-x-0123456789abcdef", d / "A2_RoiSet.zip.tmp-1-0123456789abcdef",
              d / "A1_masks.npy", d / "A1_RoiSet.zip.tmp-1-0123456789ABCDEF"]
    for p in ours + others + [young]:
        p.write_bytes(b"x")
    old = time.time() - 3600
    for p in ours + others:
        os.utime(p, (old, old))
    # A junction named like ours: not followed, not removed.
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "precious.txt").write_text("keep", encoding="utf-8")
    link = d / "A1_RoiSet.zip.tmp-9-00000000000000aa"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    os.utime(target, (old, old))               # its target looks stale too: still not ours
    assert sweep_temp_files(zp) == 2
    assert not any(p.exists() for p in ours)
    assert all(p.exists() for p in others + [young])
    assert (target / "precious.txt").read_text(encoding="utf-8") == "keep" and os.path.lexists(link)
    os.rmdir(link)


def test_opening_an_image_sweeps_its_roiset_temp_files(tiny_project):
    client, sid, out = tiny_project
    d = out / "masks" / "c1"
    left = d / "A1_RoiSet.zip.tmp-4242-0123456789abcdef"
    left.write_bytes(b"cut off")
    old = time.time() - 3600
    os.utime(left, (old, old))
    get_prepare(client, sid, "c1", "A1")
    assert not left.exists()


# ── the engine endpoint: preview, then exactly that file ──────────────────


def post_import(client, sid, path, fp, mode="replace", **body):
    return client.post(f"{API}/editor/{sid}/import-rois", json={
        "condition": "c1", "base_name": "A1", "kind": "cell", "path": str(path), "mode": mode,
        "fingerprint": fp, **body})


def test_preview_summarises_without_staging_and_apply_needs_the_same_file(tiny_project, tmp_path):
    from cellquant import paths

    client, sid, out = tiny_project
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    assert client.post(f"{API}/editor/{sid}/roiset",
                       json={"condition": "c1", "base_name": "A1", "kind": "cell"}).status_code == 200
    own = out / "masks" / "c1" / "A1_RoiSet.zip"
    back = _resaved_by_fiji(own, tmp_path / "from fiji" / "RoiSet.zip", drop=("Cell_2",))
    staged_before = set(paths.staged_dir().glob("*.npy")) if paths.staged_dir().exists() else set()
    r = post_import(client, sid, back, fp, dry_run=True)
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["staged_path"] is None
    assert (s["n_unchanged"], s["n_changed"], s["n_new"], s["n_removed"], s["n_losing"]) == (2, 0, 0, 1, 1)
    assert s["removed"] == [2] and s["losing"] == [2] and sorted(s["unchanged"]) == ["Cell_1", "Cell_3"]
    assert set(paths.staged_dir().glob("*.npy")) - staged_before == set(), "a preview stages nothing"
    # The file changes after the summary was shown: refused.
    sha = s["source_sha256"]
    with open(back, "ab") as f:
        f.write(b"\0")
    r = post_import(client, sid, back, fp, expect_sha256=sha)
    assert r.status_code == 400 and "changed since" in r.json()["detail"]
    sha = post_import(client, sid, back, fp, dry_run=True).json()["source_sha256"]
    r = post_import(client, sid, back, fp, expect_sha256=sha)
    assert r.status_code == 200, r.text
    staged = np.load(r.json()["staged_path"])
    m = make_mask()
    m[m == 2] = 0
    assert np.array_equal(staged, m)


# ── what the summary may claim: where the ROI file came from ──────────────


def test_sidecar_state_tells_current_earlier_and_unknown_apart(tmp_path):
    import hashlib

    mask = lossy_mask()
    mp, zp, _ = write_own_roiset(tmp_path, mask)
    sha = hashlib.sha256(zp.read_bytes()).hexdigest()
    assert roiset.sidecar_state(zp, None, sha) == "current"
    assert roiset.sidecar_state(zp, {"size": 1}, sha) == "earlier", "CellQuant's own zip, from another mask"
    assert roiset.sidecar_state(zp, {"size": 1}, "0" * 64) == "unknown", "another file: nothing is known"
    assert roiset.sidecar_state(tmp_path / "none.zip", None, sha) == "unknown", "no sidecar"


def test_changed_differ_counts_only_redrawn_cells_that_end_up_different(tmp_path):
    mask = lossy_mask()
    _mp, zp, _ = write_own_roiset(tmp_path, mask)
    plan = plan_import(zp, mask, "add", {})          # no sidecar: every Cell_<id> ROI is redrawn
    differ = {int(n.split("_")[1]) for n in plan.changed
              if not np.array_equal(plan.labels == int(n.split("_")[1]), mask == int(n.split("_")[1]))}
    assert plan.changed_differ == len(differ)
    assert 3 not in differ and 12 not in differ, "plain rectangles come back exactly"
    assert 9 in differ, "the cell in two pieces loses one"


def test_an_earlier_roiset_of_this_image_is_reported_as_earlier(tiny_project):
    client, sid, out = tiny_project
    assert client.post(f"{API}/editor/{sid}/roiset",
                       json={"condition": "c1", "base_name": "A1", "kind": "cell"}).status_code == 200
    own = out / "masks" / "c1" / "A1_RoiSet.zip"
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    s = post_import(client, sid, own, fp, dry_run=True).json()
    assert s["sidecar"] == "current" and s["n_unchanged"] == 3 and s["changed_differ"] == 0
    # Cell 2 deleted after the RoiSet was written: the same zip is now of an earlier mask.
    mask_path = out / "masks" / "c1" / "A1_masks.npy"
    m = np.load(mask_path)
    m[m == 2] = 0
    np.save(mask_path, m)
    fp = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    s = post_import(client, sid, own, fp, dry_run=True).json()
    assert s["sidecar"] == "earlier", s
    assert (s["n_unchanged"], s["n_changed"], s["changed_differ"], s["new"]) == (0, 2, 0, ["Cell_2"])
