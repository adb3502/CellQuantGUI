"""Task 15 (engine half): segmentation QC review.

``get_segmentation_overview`` reads the saved masks (read-only, in bounded
chunks) and flags image sets whose cell count or cell size is far from their
condition's median, for the person to look at in the editor. Nothing edits
masks. ``propose_navigation`` can open the editor at one image set (names
checked against the experiment).
"""
from __future__ import annotations

import asyncio
import io
import base64
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from cellquant.ai.evals.fixtures import cell_labels
from cellquant.ai.providers.base import ToolCall
from cellquant.ai.tools import TOOLS, execute
from cellquant.ai.tools.qc import MAX_IMAGE_SETS

from .conftest import make_dataset, scan, snapshot
from .test_tools import make_ctx, payload

SHAPE = (96, 96)


def run(ctx, name, args=None):
    return asyncio.run(execute(ctx, ToolCall("c1", name, args or {})))


def save_masks(session, condition, base, labels):
    path = Path(session.directory) / "masks" / condition / f"{base}_masks.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, labels)


@pytest.fixture
def qc_project(client, tmp_path):
    from cellquant.api.dependencies import get_session_manager

    folder = make_dataset(tmp_path / "qc data" / "exp", {"ctrl": ["A1", "A2", "A3", "A4"], "drug": ["B1", "B2", "B3"]},
                          shape=SHAPE)
    session = scan(client, folder)
    for cond, bases in {"ctrl": ["A1", "A2", "A3", "A4"], "drug": ["B1", "B2", "B3"]}.items():
        for b in bases:
            save_masks(session, cond, b, cell_labels(SHAPE, "normal"))
    yield session
    get_session_manager().release_all_locks()


def rows(out):
    return {(r["condition"], r["base_name"]): r for r in out["image_sets"]}


def test_counts_and_area_percentiles(qc_project):
    out = payload(run(make_ctx(qc_project), "get_segmentation_overview")[0])
    a1 = rows(out)[("ctrl", "A1")]
    areas = np.bincount(cell_labels(SHAPE).ravel())[1:]
    assert a1["n_cells"] == len(areas) == 16
    assert a1["area_p50"] == float(np.percentile(areas, 50)) and a1["flags"] == []
    assert out["conditions"]["ctrl"]["median_cells"] == 16


def test_over_segmented_image_is_flagged(qc_project):
    save_masks(qc_project, "ctrl", "A3", cell_labels(SHAPE, "over"))  # 4x the cells, a quarter of the size
    out = payload(run(make_ctx(qc_project), "get_segmentation_overview")[0])
    a3 = rows(out)[("ctrl", "A3")]
    assert a3["n_cells"] == 64 and set(a3["flags"]) == {"many_cells", "small_cells"}
    assert a3["editor"] == {"condition": "ctrl", "base_name": "A3"}
    assert [r["base_name"] for r in out["image_sets"]][0] == "A3"  # flagged image sets come first
    assert all(r["flags"] == [] for k, r in rows(out).items() if k != ("ctrl", "A3"))


def test_under_segmented_image_is_flagged(qc_project):
    save_masks(qc_project, "drug", "B2", cell_labels(SHAPE, "under"))
    b2 = rows(payload(run(make_ctx(qc_project), "get_segmentation_overview")[0]))[("drug", "B2")]
    assert set(b2["flags"]) == {"few_cells", "large_cells"}


def test_image_sets_without_masks_are_listed(qc_project):
    (Path(qc_project.directory) / "masks" / "drug" / "B1_masks.npy").unlink()
    out = payload(run(make_ctx(qc_project), "get_segmentation_overview", {"condition": "drug"})[0])
    assert rows(out)[("drug", "B1")]["has_masks"] is False and set(c for c, _ in rows(out)) == {"drug"}


def test_condition_is_checked(qc_project):
    r, _, _ = run(make_ctx(qc_project), "get_segmentation_overview", {"condition": "nope"})
    assert r.is_error and "condition" in r.content


def test_at_most_100_image_sets(client, tmp_path):
    from cellquant.api.dependencies import get_session_manager

    bases = [f"S{i:03d}" for i in range(120)]
    folder = make_dataset(tmp_path / "many sets" / "exp", {"c": bases}, channels=("DAPI",), shape=(24, 24))
    session = scan(client, folder)
    try:
        out = payload(run(make_ctx(session), "get_segmentation_overview")[0])
        assert len(out["image_sets"]) == MAX_IMAGE_SETS == 100 and out["truncated"] is True
        assert out["n_image_sets"] == 120
    finally:
        get_session_manager().release_all_locks()


def test_reading_a_huge_mask_is_bounded(qc_project):
    import tracemalloc

    side = 6000
    path = Path(qc_project.directory) / "masks" / "ctrl" / "A1_masks.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(side, side))
    mm[100:300, 100:300] = 1
    mm[5000:5100, 5000:5100] = 2
    mm.flush()
    del mm
    tracemalloc.start()
    try:
        out = payload(run(make_ctx(qc_project), "get_segmentation_overview", {"condition": "ctrl"})[0])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    a1 = rows(out)[("ctrl", "A1")]
    assert a1["n_cells"] == 2 and a1["area_p90"] == pytest.approx(37000, rel=0.01)
    assert peak < 64 * 1024 * 1024, f"{peak / 1e6:.0f} MB"


def test_overview_never_writes(qc_project):
    root = Path(qc_project.directory).parent
    before = snapshot(root)
    run(make_ctx(qc_project), "get_segmentation_overview")
    assert snapshot(root) == before


def test_no_tool_edits_masks():
    assert not [n for n in TOOLS if any(w in n for w in ("mask", "edit", "split", "merge", "erase", "draw"))]


# ── Into the editor at one image set ───────────────────────────────


def test_navigation_opens_the_editor_at_an_image_set(qc_project):
    r, p, _ = run(make_ctx(qc_project), "propose_navigation",
                  {"target": "editor", "condition": "ctrl", "base_name": "A3", "reason": "many small cells"})
    assert not r.is_error and p.navigate.route == "/editor?condition=ctrl&base=A3"
    assert p.navigate.condition == "ctrl" and p.navigate.base_name == "A3"


@pytest.mark.parametrize("args, fragment", [
    ({"target": "editor", "condition": "ctrl", "base_name": "Z9"}, "image set"),
    ({"target": "editor", "condition": "nope", "base_name": "A1"}, "condition"),
    ({"target": "editor", "condition": "ctrl"}, "both"),
    ({"target": "results", "condition": "ctrl", "base_name": "A1"}, "only"),
])
def test_editor_target_is_validated(qc_project, args, fragment):
    r, p, _ = run(make_ctx(qc_project), "propose_navigation", {**args, "reason": "r"})
    assert r.is_error and p is None and fragment in r.content


def test_editor_route_is_url_encoded(client, tmp_path):
    from cellquant.api.dependencies import get_session_manager

    folder = make_dataset(tmp_path / "enc data" / "exp", {"FCCP 1uM & co": ["A1"]}, shape=(24, 24))
    session = scan(client, folder)
    try:
        _, p, _ = run(make_ctx(session), "propose_navigation",
                      {"target": "editor", "condition": "FCCP 1uM & co", "base_name": "A1", "reason": "r"})
        assert p.navigate.route == "/editor?condition=FCCP%201uM%20%26%20co&base=A1"
    finally:
        get_session_manager().release_all_locks()


# ── Outlined previews ──────────────────────────────────────────────


def test_outlines_only_on_cell_boundaries(qc_project):
    path = Path(qc_project.conditions["ctrl"]["image_sets"]["A1"]["DAPI"])
    tifffile.imwrite(path, np.full((200, 200), 1000, np.uint16))
    qc_project.conditions["ctrl"]["image_sets"]["A1"]["DAPI"] = str(path)
    labels = np.zeros((200, 200), np.int32)
    labels[40:120, 60:160] = 1
    save_masks(qc_project, "ctrl", "A1", labels)
    r, _, _ = run(make_ctx(qc_project), "get_image_preview",
                  {"condition": "ctrl", "base_name": "A1", "channel": "DAPI", "with_masks": True})
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(r.images[0].data_b64))))  # 100x100, scale 0.5
    yellow = (img[..., 0] == 255) & (img[..., 1] == 255) & (img[..., 2] == 0)
    assert yellow.sum() > 0 and payload(r)["n_cells"] == 1
    assert not yellow[23:57, 33:77].any()  # inside the cell, away from its edge
    ys, xs = np.nonzero(yellow)
    assert ys.min() >= 19 and ys.max() <= 60 and xs.min() >= 29 and xs.max() <= 80  # on its boundary only


def test_overview_payload_is_bounded(client, tmp_path):
    import json

    from cellquant.ai.tools.qc import MAX_PAYLOAD_CHARS, overview
    from cellquant.api.dependencies import get_session_manager

    bases = [f"image set {i:03d} " + "q" * 150 for i in range(100)]
    folder = make_dataset(tmp_path / "long names" / "exp", {"condition " + "w" * 150: bases}, channels=("DAPI",),
                          shape=(24, 24))
    session = scan(client, folder)
    try:
        out = overview(session)
        assert len(json.dumps(out, ensure_ascii=False)) <= MAX_PAYLOAD_CHARS and out["truncated"] is True
    finally:
        get_session_manager().release_all_locks()
