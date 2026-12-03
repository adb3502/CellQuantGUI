"""Checks against output of real ImageJ (1.54p), in the default suite.

The fixtures were made by ``test_imagej_oracle.py`` with Fiji's own ImageJ
(``CELLQUANT_FIJI_DIR=... CELLQUANT_IMAGEJ_ORACLE_UPDATE=1``):

- ``cellquant_written/cells_RoiSet.zip``: the RoiSet CellQuant writes for
  ``fixture_data.fixture_mask()``, and ``imagej_read.json``: what ImageJ's
  RoiDecoder (read as RoiManager.openZip reads) made of it, masks included.
- ``imagej_written/ImageJ RoiSet.zip``: ROIs of every kind written by ImageJ's
  RoiEncoder, and ``imagej_masks.json``: ImageJ's own mask of each.
"""
import json
import shutil

import numpy as np
import pytest

from cellquant.core.io.roi_export import load_roiset
from cellquant.editor.roi_import import rasterize
from cellquant.editor.roiset import write_roiset
from tests.editor.imagej_oracle import oracle
from tests.editor.imagej_oracle.fixture_data import fixture_mask
from tests.editor.imagej_oracle.test_imagej_oracle import check_imagej_reads

FIX = oracle.FIXTURES


def test_the_roiset_imagej_checked_is_still_what_cellquant_writes(tmp_path):
    """If this fails the writer changed: run test_imagej_oracle.py with ImageJ again
    (and refresh the fixtures) before trusting the new output."""
    folder = tmp_path / "fixture mask"
    folder.mkdir()
    np.save(folder / "cells_masks.npy", fixture_mask())
    write_roiset(folder / "cells_masks.npy", folder / "cells_RoiSet.zip")
    assert (folder / "cells_RoiSet.zip").read_bytes() == (FIX / "cellquant_written" / "cells_RoiSet.zip").read_bytes()


def test_imagej_read_every_cell_as_cellquant_promises():
    data = json.loads((FIX / "cellquant_written" / "imagej_read.json").read_text(encoding="utf-8"))
    assert data["imagej"].startswith("ij-")
    exact, lossy = check_imagej_reads(data["rois"], fixture_mask())
    assert (exact, lossy) == (19, 2)                 # lossy: the ring and the two fragments


def test_cellquant_rasterises_imagej_rois_as_imagej_does(tmp_path):
    data = json.loads((FIX / "imagej_written" / "imagej_masks.json").read_text(encoding="utf-8"))
    zp = tmp_path / "from imagej" / "ImageJ RoiSet.zip"
    zp.parent.mkdir()
    shutil.copyfile(FIX / "imagej_written" / "ImageJ RoiSet.zip", zp)
    skipped: list[str] = []
    loaded = dict(load_roiset(zp, skipped))
    areas = [r for r in data["rois"] if r["area"]]
    assert sorted(loaded) == sorted(r["name"] for r in areas)
    assert sorted(s.split(":")[0] for s in skipped) == sorted(r["name"] for r in data["rois"] if not r["area"])
    kinds = {loaded[r["name"]].kind for r in areas}
    assert {"rect", "oval", "polygon", "freehand", "traced", "composite"} <= kinds
    bad = []
    for r in areas:
        x, y, w, h = r["bounds"]
        res = rasterize([(r["name"], loaded[r["name"]])], (y + h + 2, x + w + 2))
        got = oracle.pixels_of(res.labels, int(res.labels.max())) if res.labels.max() else set()
        want = oracle.mask_pixels(r)
        if got != want:
            bad.append(f"{r['name']}: missing {len(want - got)}, extra {len(got - want)}")
    assert bad == [], bad


@pytest.mark.parametrize("zip_name, masks", [("fuzz RoiSet.zip", "imagej_masks.json"), ("ties RoiSet.zip", "ties_masks.json")])
def test_cellquant_rasterises_random_imagej_rois_as_imagej_does(tmp_path, zip_name, masks):
    """fixtures/imagej_fuzz: ``ImageJOracle.java fuzz`` (seed/n in oracle.py), 100 of each
    area kind, and the ROIs of a 6000-ROI run whose mask depends on ImageJ's 1e-8 edge
    epsilon; ImageJ's own mask of each kept as a digest."""
    data = json.loads((FIX / "imagej_fuzz" / masks).read_text(encoding="utf-8"))
    zp = tmp_path / "from imagej" / zip_name
    zp.parent.mkdir()
    shutil.copyfile(FIX / "imagej_fuzz" / zip_name, zp)
    skipped: list[str] = []
    loaded = dict(load_roiset(zp, skipped))
    assert skipped == [] and len(data["rois"]) == len(loaded) > 0
    if zip_name.startswith("fuzz"):
        assert len(loaded) == oracle.FUZZ_FIXTURE_N
    bad = []
    for r in data["rois"]:
        x, y, w, h = r["bounds"]
        res = rasterize([(r["name"], loaded[r["name"]])], (y + h + 2, x + w + 2))
        got = oracle.pixels_of(res.labels, int(res.labels.max())) if res.labels.max() else set()
        if oracle.mask_digest(got) != r["mask_sha1"]:
            bad.append(r["name"])
    assert bad == [], bad
