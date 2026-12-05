"""results_view and the sort/filter parameters of the results page endpoint (Studio Panels Task 15)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellquant.api.dependencies import get_session_manager
from cellquant.results_view import Filter, ViewError, results_order, results_version

from tests.editor.conftest import engine_client, tiny_files, tiny_project  # noqa: F401 (fixtures)

API = "/api/v1"
REF = Path(__file__).parent / "fixtures" / "results_page_ref.json"


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Condition": ["ctrl", "ctrl", "h2o2", "h2o2", "ctrl", "h2o2"],
        "ImageSet": ["s1", "s1", "s1", "s2", "s2", "s2"],
        "CellID": [1, 2, 1, 1, 3, 2],
        "Area": [120.0, np.nan, 80.0, 120.0, 95.5, 120.0],
        "TMRM_CTCF": [5.0, 7.0, np.nan, 1.0, 9.0, 3.0],
        "is_outlier_TMRM": [False, True, False, False, False, False],
        "is_saturated": [False, False, False, True, False, False],
        "is_dim": [False, False, False, False, False, True],
        "is_excluded_by_hand": [True, False, False, False, False, False],  # an is_* column that is not a flag
        "Note": ["a", "b", "c", None, "e", "f"],
    })


@pytest.fixture
def tiny_project_quantified(tiny_project):  # noqa: F811
    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    session.results_df = frame()
    yield client, sid, session


def page(client, sid, n=0, **params):
    r = client.get(f"{API}/quantification/results/{sid}/page/{n}", params=params)
    return r


def test_page_without_new_params_is_identical_to_before(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    got = {str(n): page(client, sid, n, per_page=4).text for n in (0, 1)}
    if os.environ.get("CQ_CAPTURE_RESULTS_REF"):
        REF.parent.mkdir(exist_ok=True)
        REF.write_text(json.dumps(got, indent=1), encoding="utf-8")
    assert got == json.loads(REF.read_text(encoding="utf-8"))


def test_sort_desc_puts_nan_last_and_is_stable():
    df = frame()
    assert results_order(df, sort="Area").tolist() == [2, 4, 0, 3, 5, 1]
    assert results_order(df, sort="Area", desc=True).tolist() == [0, 3, 5, 4, 2, 1]
    assert results_order(df, sort="TMRM_CTCF", desc=True).tolist() == [4, 1, 0, 5, 3, 2]
    assert results_order(df, sort="Note", desc=True).tolist() == [5, 4, 2, 1, 0, 3]


def test_hide_flagged_uses_the_page_flag_rule():
    df = frame()
    assert results_order(df, hide_flagged=True).tolist() == [0, 2, 4]  # 0 has only a non-flag is_* column
    for col in ("is_outlier_TMRM", "is_saturated", "is_dim"):
        one = df[["Condition", col]]
        assert len(results_order(one, hide_flagged=True)) == len(df) - 1, col
    low = df.assign(low_confidence_background=[False] * 5 + [True])[["Condition", "low_confidence_background"]]
    assert results_order(low, hide_flagged=True).tolist() == [0, 1, 2, 3, 4]


def test_hide_flagged_hides_a_cell_with_no_nucleus_only():
    """has_nucleus flags a cell when it is False (its nucleus / cytoplasm values are empty);
    True and a missing value (a cell of an image measured without regions) are no finding."""
    df = pd.DataFrame({"Condition": ["a"] * 4, "has_nucleus": [True, False, None, True]})
    assert results_order(df, hide_flagged=True).tolist() == [0, 2, 3]
    assert results_order(df.astype({"has_nucleus": "boolean"}), hide_flagged=True).tolist() == [0, 2, 3]


def test_filters_ge_le_eq_true_false_and_conditions():
    df = frame()
    assert results_order(df, filters=[Filter("Area", "ge", 100)]).tolist() == [0, 3, 5]
    assert results_order(df, filters=[Filter("Area", "le", 95.5)]).tolist() == [2, 4]
    assert results_order(df, filters=[Filter("ImageSet", "eq", "s2")]).tolist() == [3, 4, 5]
    assert results_order(df, filters=[Filter("is_saturated", "is_true")]).tolist() == [3]
    assert results_order(df, filters=[Filter("is_dim", "is_false")]).tolist() == [0, 1, 2, 3, 4]
    assert results_order(df, conditions=["h2o2"]).tolist() == [2, 3, 5]
    assert results_order(df, conditions=["h2o2"], sort="TMRM_CTCF").tolist() == [3, 5, 2]


def test_unknown_column_is_422(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    r = page(client, sid, sort="Nope")
    assert r.status_code == 422 and r.json()["detail"] == "Unknown column Nope"
    r = page(client, sid, filters=json.dumps([{"col": "Area", "op": "gt", "value": 1}]))
    assert r.status_code == 422 and r.json()["detail"] == "Unknown filter gt"
    with pytest.raises(ViewError):
        results_order(frame(), filters=[Filter("Nope", "ge", 1)])


def test_sorted_page_carries_row_ids_counts_and_version(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    body = page(client, sid, 0, per_page=2, sort="Area", desc="true", hide_flagged="true").json()
    assert body["row_ids"] == [0, 4]
    assert [r["CellID"] for r in body["data"]] == [1, 3]
    assert body["total_rows"] == 3 and body["unfiltered_rows"] == 6 and body["total_pages"] == 2
    assert body["version"] == results_version(get_session_manager().find_session(sid).results_df)
    second = page(client, sid, 1, per_page=2, sort="Area", desc="true", hide_flagged="true").json()
    assert second["row_ids"] == [2]
    filtered = page(client, sid, 0, conditions=["ctrl"], filters=json.dumps([{"col": "Area", "op": "ge", "value": 100}])).json()
    assert filtered["row_ids"] == [0]
    everything = page(client, sid, 0, sort="CellID").json()  # a missing value comes back as null, as before
    assert [r["Area"] for r in everything["data"] if r["Area"] is None] == [None]


def test_version_changes_when_results_are_replaced(tiny_project_quantified):
    client, sid, session = tiny_project_quantified
    v1 = page(client, sid, sort="Area").json()["version"]
    assert page(client, sid, sort="Area").json()["version"] == v1
    session.results_df = frame().assign(Area=lambda d: d["Area"] + 1)
    assert page(client, sid, sort="Area").json()["version"] != v1


@pytest.mark.slow
def test_sort_and_first_page_of_100k_rows_under_300_ms():
    rng = np.random.default_rng(0)
    n = 100_000
    df = pd.DataFrame({
        "Condition": rng.choice(["a", "b", "c", "d"], n),
        "Area": rng.normal(500, 100, n),
        "TMRM_CTCF": rng.normal(1e6, 2e5, n),
        "is_outlier_TMRM": rng.random(n) < 0.02,
        "is_dim": rng.random(n) < 0.01,
    })
    results_order(df, sort="TMRM_CTCF", desc=True, hide_flagged=True)  # warm
    t = time.perf_counter()
    order = results_order(df, sort="TMRM_CTCF", desc=True, hide_flagged=True)
    rows = df.iloc[order[:500]].to_dict(orient="records")
    elapsed = time.perf_counter() - t
    assert len(rows) == 500 and elapsed < 0.3, elapsed
