"""The statistics endpoint and the statistics exports (CSV, and the Excel sheets)."""
import io

import pandas as pd
import pytest

from cellquant.api.dependencies import get_session_manager
from cellquant.core.stats import Measurement, compare_conditions, select_cells

from tests.editor.conftest import engine_client, tiny_files, tiny_project  # noqa: F401 (fixtures)
from tests.test_stats_engine import synthetic

API = "/api/v1"
NAMES = ["DMSO", "A", "B", "C"]


@pytest.fixture
def quantified(tiny_project):  # noqa: F811
    client, sid, _ = tiny_project
    session = get_session_manager().find_session(sid)
    df = synthetic(NAMES, 3, 12, seed=21)
    df["Y_CTCF"] = df["X_CTCF"] * 2
    df["is_outlier_X"] = df.index % 7 == 0
    session.results_df = df
    yield client, sid, df


REQ = {"measurement": {"column": "X_CTCF"}, "order": NAMES, "reference": "DMSO"}


def test_endpoint_returns_every_level_for_the_figures_cells(quantified):
    client, sid, df = quantified
    r = client.post(f"{API}/quantification/statistics/{sid}", json=REQ)
    assert r.status_code == 200, r.text
    body = r.json()
    want = compare_conditions(select_cells(df, Measurement(column="X_CTCF")), order=NAMES, reference="DMSO")
    assert body["n_cells"] == len(df)  # flagged outliers stay in, as in the figure
    for level in ("cells", "fields"):
        for fam in ("nonparametric", "parametric"):
            got = [c["p_adjusted"] for c in body["levels"][level][fam]["comparisons"]]
            assert got == pytest.approx([c["p_adjusted"] for c in want["levels"][level][fam]["comparisons"]], rel=1e-12)
    assert body["measurement"] == "X_CTCF" and body["filters"] == {"exclude_zeros": False, "positive_only": False}


def test_endpoint_refuses_unknown_columns(quantified):
    client, sid, _ = quantified
    r = client.post(f"{API}/quantification/statistics/{sid}", json={**REQ, "measurement": {"column": "Nope"}})
    assert r.status_code == 422 and r.json()["detail"] == "Unknown column Nope"
    r = client.post(f"{API}/quantification/statistics/{sid}", json={**REQ, "measurement": {"numerator": "X_CTCF"}})
    assert r.status_code == 422


def test_statistics_csv_export(quantified):
    client, sid, _ = quantified
    r = client.post(f"{API}/export/statistics/{sid}", json=REQ)
    assert r.status_code == 200, r.text
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8")))
    assert set(df["Table"]) == {"Summary by condition", "Statistics (cells)", "Statistics (fields)"}
    tests = set(df["Test"].dropna())
    assert {"Kruskal-Wallis test", "Dunn's test", "Welch's ANOVA", "Welch's t test"} <= tests
    for col in ("P", "Adjusted P", "Effect size", "Effect size value", "df", "n", "n reference"):
        assert col in df.columns


def test_excel_export_adds_the_statistics_sheets(quantified):
    openpyxl = pytest.importorskip("openpyxl", reason="no Excel writer in this environment (the engine declares none)")
    client, sid, _ = quantified
    r = client.post(f"{API}/export/excel/{sid}", json=REQ)
    assert r.status_code == 200, r.text
    wb = openpyxl.load_workbook(io.BytesIO(r.content))
    assert wb.sheetnames[1:] == ["Summary by condition", "Statistics (cells)", "Statistics (fields)"]
    summary = pd.read_excel(io.BytesIO(r.content), sheet_name="Summary by condition")
    assert set(summary["Measurement"]) == {"X_CTCF", "Y_CTCF"}


def test_excel_sheets_cover_the_figures_measurement_then_every_ctcf_column():
    """What the Excel export writes, without needing an Excel writer."""
    from cellquant.api.schemas.quantification import StatisticsRequest
    from cellquant.api.statistics import export_measurements
    from cellquant.core.stats.tables import statistics_sheets

    df = synthetic(NAMES, 3, 12, seed=22)
    df["Y_CTCF"] = df["X_CTCF"] * 2
    df["Red_CTCF"] = df["X_CTCF"] + 1
    req = StatisticsRequest(measurement={"numerator": "Red_CTCF", "denominator": "X_CTCF"}, order=NAMES, reference="DMSO")
    got = export_measurements(df, req)
    assert [m for m, _ in got] == ["Red_CTCF / X_CTCF", "X_CTCF", "Y_CTCF", "Red_CTCF"]
    sheets = statistics_sheets(got)
    assert list(sheets) == ["Summary by condition", "Statistics (cells)", "Statistics (fields)"]
    assert export_measurements(df, None)[0][0] == "X_CTCF"
    assert statistics_sheets([]) == {}


def test_a_read_only_project_gets_statistics_but_cannot_export(quantified):
    client, sid, _ = quantified
    session = get_session_manager().find_session(sid)
    session.read_only = True
    try:
        assert client.post(f"{API}/quantification/statistics/{sid}", json=REQ).status_code == 200
        assert client.post(f"{API}/export/statistics/{sid}", json=REQ).status_code == 423
    finally:
        session.read_only = False
