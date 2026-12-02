"""editor.ops.apply_op: the one implementation of the Mask-menu operations."""
from pathlib import Path

import numpy as np
import pytest

from cellquant.api.dependencies import get_session_manager
from cellquant.editor.ops import apply_op

# mask_utils uses skimage's deprecated binary_dilation/erosion; that code is moved, not changed.
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*binary_(dilation|erosion).*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:Parameter `min_size` is deprecated:FutureWarning"),  # remove_small_objects
]

REF = np.load(Path(__file__).parent / "fixtures" / "menu_ops_reference.npz")
API = "/api/v1"
SEL = [2, 3]

# case name in the reference -> apply_op arguments (captured from the legacy endpoints)
CASES = {
    "dilate_all": ("dilate", [], dict(iterations=2)),
    "dilate_sel": ("dilate", SEL, dict(iterations=2)),
    "erode_all": ("erode", [], dict(iterations=2)),
    "erode_sel": ("erode", SEL, dict(iterations=2)),
    "fill_holes_all": ("fill_holes", [], dict()),
    "fill_holes_small": ("fill_holes", [], dict(max_hole_size=10)),
    "clean_small_all": ("clean_small", [], dict(min_size=50)),
    "smooth_all": ("smooth", [], dict(sigma=2.0)),     # golden record of the repaired smooth
    "smooth_sel": ("smooth", SEL, dict(sigma=2.0)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_apply_op_matches_captured_reference(case):
    op, ids, kw = CASES[case]
    src = REF["input"]
    before = src.copy()
    got = apply_op(src, op, ids, **kw)
    assert np.array_equal(got, REF[case])
    assert np.array_equal(src, before), "input must not be modified"
    assert not np.array_equal(got, before), "reference case must actually change something"


def test_legacy_endpoints_now_call_apply_op(tiny_project):
    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    src = REF["input"]
    calls = [
        ("dilate", {"cell_ids": SEL, "iterations": 2}, "dilate", SEL, dict(iterations=2)),
        ("erode", {"cell_ids": [], "iterations": 1}, "erode", [], dict(iterations=1)),
        ("fill-holes", {}, "fill_holes", [], dict()),
        ("clean-small", {"min_size": 20}, "clean_small", [], dict(min_size=20)),
    ]
    for endpoint, body, op, ids, kw in calls:
        session.masks.setdefault("c1", {})["A1"] = src.copy()
        r = client.put(f"{API}/masks/{sid}/c1/A1/{endpoint}", json=body)
        assert r.status_code == 200, r.text
        assert np.array_equal(session.masks["c1"]["A1"], apply_op(src, op, ids, **kw)), endpoint


def test_smooth_endpoint_runs_and_matches_apply_op(tiny_project):
    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    src = REF["input"]
    session.masks.setdefault("c1", {})["A1"] = src.copy()
    r = client.put(f"{API}/masks/{sid}/c1/A1/smooth", json={"cell_ids": [], "sigma": 2.0})
    assert r.status_code == 200, r.text
    assert np.array_equal(session.masks["c1"]["A1"], apply_op(src, "smooth", [], sigma=2.0))


def _holed_cells():
    m = np.zeros((40, 80), np.int32)
    m[5:25, 5:25] = 1
    m[10:14, 10:14] = 0     # hole in cell 1
    m[5:25, 40:60] = 2
    m[12:16, 48:52] = 0     # hole in cell 2
    m[30:34, 5:9] = 3       # 16 px, untouched bystander
    return m


def test_fill_holes_selection_fills_only_selected():
    m = _holed_cells()
    out = apply_op(m, "fill_holes", [1])
    assert (out[10:14, 10:14] == 1).all()
    assert (out[12:16, 48:52] == 0).all()
    changed = out != m
    assert changed.sum() == 16 and changed[10:14, 10:14].all()


def test_fill_holes_selection_leaves_an_enclosed_other_cell_alone():
    m = np.zeros((30, 30), np.int32)
    m[2:20, 2:20] = 1
    m[8:14, 8:14] = 0
    m[10:12, 10:12] = 5     # a different cell sitting inside cell 1's hole
    out = apply_op(m, "fill_holes", [1])
    assert (out[10:12, 10:12] == 5).all()
    assert out[8, 8] == 1


def test_clean_small_selection_removes_only_selected_small_and_keeps_ids():
    m = np.zeros((40, 60), np.int32)
    m[2:12, 2:12] = 4       # 100 px, selected but big enough
    m[20:23, 2:5] = 7       # 9 px, selected: removed
    m[30:33, 30:33] = 9     # 9 px, not selected: kept
    out = apply_op(m, "clean_small", [4, 7], min_size=50)
    assert (out[2:12, 2:12] == 4).all()
    assert (out[20:23, 2:5] == 0).all()
    assert (out[30:33, 30:33] == 9).all()
    assert set(np.unique(out)) == {0, 4, 9}, "no sequential relabel with a selection"


def test_clean_small_without_selection_relabels_sequentially():
    m = np.zeros((40, 60), np.int32)
    m[2:12, 2:12] = 4
    m[20:23, 2:5] = 7
    m[30:40, 30:40] = 9
    out = apply_op(m, "clean_small", [], min_size=50)
    assert set(np.unique(out)) == {0, 1, 2}


def test_unknown_op_is_rejected():
    with pytest.raises(ValueError):
        apply_op(np.zeros((4, 4), np.int32), "sharpen", [])
