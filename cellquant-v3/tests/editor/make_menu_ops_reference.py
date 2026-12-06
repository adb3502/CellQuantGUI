"""One-off capture of ``tests/editor/fixtures/menu_ops_reference.npz``.

Run once, against the legacy ``masks.py`` endpoints as they were BEFORE the
move into ``editor/ops.py``::

    pytest tests/editor/make_menu_ops_reference.py -p no:cacheprovider

(Not collected by default: the file name does not start with ``test_``.)
The reference proves the move changed nothing; ``test_ops.py`` compares
``apply_op`` against it case by case. Those endpoints were removed with the
old editor paths, so this file is the record of how the reference was made;
it cannot run again.
"""
from pathlib import Path

import numpy as np

from cellquant.api.dependencies import get_session_manager

API = "/api/v1"
OUT = Path(__file__).parent / "fixtures" / "menu_ops_reference.npz"
SELECTION = [2, 3]


def reference_input() -> np.ndarray:
    """Touching cells, a holed cell, tiny cells, a ragged cell. 120x160."""
    m = np.zeros((120, 160), np.int32)
    m[10:40, 10:40] = 1
    m[10:40, 40:60] = 2          # touches cell 1
    m[60:100, 20:70] = 3
    m[70:75, 30:35] = 0          # a 25 px hole in cell 3
    m[80:82, 50:52] = 0          # a 4 px hole in cell 3
    m[20:23, 100:103] = 4        # 9 px cell
    m[30:60, 110:150] = 5
    m[35:40, 140:150] = 0        # notch on cell 5's edge
    m[55:60, 112:116] = 0
    m[90:96, 120:123] = 6        # 18 px cell
    m[100:110, 130:150] = 7
    m[104:106, 138:141] = 0      # 6 px hole in cell 7
    return m


# smooth was never captured from the original endpoint: mask_utils.smooth_boundaries
# passed ``iterations=`` to skimage's binary_dilation, which the installed skimage
# rejects (TypeError), so the legacy smooth endpoint never returned a result. Its
# two cases below are a golden record of the repaired function (open, then close,
# per cell; see tests/editor/test_smooth.py for what it must do).
# (case name, endpoint, body). Whole-image cases pass no selection.
CASES = [
    ("dilate_all", "dilate", {"cell_ids": [], "iterations": 2}),
    ("dilate_sel", "dilate", {"cell_ids": SELECTION, "iterations": 2}),
    ("erode_all", "erode", {"cell_ids": [], "iterations": 2}),
    ("erode_sel", "erode", {"cell_ids": SELECTION, "iterations": 2}),
    ("fill_holes_all", "fill-holes", {}),
    ("fill_holes_small", "fill-holes", {"max_hole_size": 10}),
    ("clean_small_all", "clean-small", {"min_size": 50}),
    ("smooth_all", "smooth", {"cell_ids": [], "sigma": 2.0}),
    ("smooth_sel", "smooth", {"cell_ids": SELECTION, "sigma": 2.0}),
]


def test_capture_reference(tiny_project):
    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    base = reference_input()
    out = {"input": base}
    for name, endpoint, body in CASES:
        session.masks.setdefault("c1", {})["A1"] = base.copy()
        r = client.put(f"{API}/masks/{sid}/c1/A1/{endpoint}", json=body)
        assert r.status_code == 200, r.text
        out[name] = np.array(session.masks["c1"]["A1"])
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **out)
