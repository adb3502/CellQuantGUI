"""editor.flags: outlier and qc_rejected flags for the cell list."""
import numpy as np
import pandas as pd
import pytest

from cellquant.api.dependencies import get_session_manager
from cellquant.editor import state
from cellquant.editor.flags import compute_flags, image_is_stale

from tests.editor.conftest import make_mask

COND, BASE = "c1", "A1"
OUTLIER_ID, REJECTED_ID = 1, 3


@pytest.fixture
def tiny_project_quantified(tiny_project):
    """``tiny_project`` whose A1 mask (cells 1..3) has a results table where cell 1 is an
    area outlier, cell 2 is clean and cell 3 was QC-rejected (no row). Built directly on the
    session: it needs no quantification run."""
    client, sid, out = tiny_project
    session = get_session_manager().find_session(sid)
    session.results_df = pd.DataFrame({
        "Condition": [COND, COND, "c2"],
        "ImageSet": [BASE, BASE, BASE],
        "CellID": [1, 2, 3],
        "Area": [1200, 2000, 3200],
        "is_outlier_area": [True, False, True],   # c2's row must not leak into c1
        "is_outlier_ctcf": [False, False, False],
    })
    yield session, out


def ids_of_mask():
    return [int(i) for i in np.unique(make_mask()) if i]


def test_flags_map_outlier_columns(tiny_project_quantified):
    session, _ = tiny_project_quantified
    r = compute_flags(session.results_df, COND, BASE, ids_of_mask(), stale=False)
    assert r["quantified"] and not r["stale"]
    assert r["flags"][OUTLIER_ID] == ["outlier:area"]
    assert 2 not in r["flags"]


def test_flags_mark_qc_rejected_cells(tiny_project_quantified):
    session, _ = tiny_project_quantified
    r = compute_flags(session.results_df, COND, BASE, ids_of_mask(), stale=False)
    assert r["flags"][REJECTED_ID] == ["qc_rejected"]


def test_stale_image_gets_no_qc_rejected(tiny_project_quantified):
    session, _ = tiny_project_quantified
    state.mark_saved(session, "cell", COND, BASE, "bob")
    stale = image_is_stale(state.load_state(session), COND, BASE)
    assert stale
    r = compute_flags(session.results_df, COND, BASE, ids_of_mask() + [4], stale=stale)
    assert r["stale"] is True and r["quantified"] is True
    assert REJECTED_ID not in r["flags"] and 4 not in r["flags"]
    assert r["flags"][OUTLIER_ID] == ["outlier:area"]


def test_flags_unquantified_image(tiny_project):
    _, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    r = compute_flags(session.results_df, COND, BASE, ids_of_mask(), stale=False)
    assert r == {"quantified": False, "stale": False, "flags": {}}


def test_image_is_stale_checks_cell_and_nuclear_only_for_this_image(tiny_project):
    _, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    st = state.load_state(session)
    assert not image_is_stale(st, COND, BASE)
    state.mark_saved(session, "nuclear", COND, BASE, "bob")
    st = state.load_state(session)
    assert image_is_stale(st, COND, BASE)
    assert not image_is_stale(st, COND, "A2") and not image_is_stale(st, "c2", BASE)


def test_outlier_flag_for_cell_absent_from_mask_is_dropped():
    df = pd.DataFrame({"Condition": ["c"], "ImageSet": ["i"], "CellID": [9],
                       "is_outlier_area": [True]})
    r = compute_flags(df, "c", "i", [1], stale=False)
    assert r["flags"] == {1: ["qc_rejected"]}


def test_nan_outlier_values_are_not_flags():
    df = pd.DataFrame({"Condition": ["c", "c"], "ImageSet": ["i", "i"], "CellID": [1, 2],
                       "is_outlier_area": [np.nan, True]})
    r = compute_flags(df, "c", "i", [1, 2], stale=False)
    assert r["flags"] == {2: ["outlier:area"]}


def test_no_results_table_at_all():
    assert compute_flags(None, "c", "i", [1], stale=False)["quantified"] is False
