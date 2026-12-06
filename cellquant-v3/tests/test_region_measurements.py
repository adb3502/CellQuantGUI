"""Nucleus-only and cytoplasm-only measurements per channel (plan 2026-12-04, Task 4).

Hand-computed cell: a 20x20 cell (A = 400) on a flat background b = 100, a
10x10 nucleus inside it (A_n = 100) at 500, cytoplasm (300 pixels) at 300.

    Nuc_CTCF  = 100*500 - 100*100   = 40,000    Nuc_Mean  = 400
    Cyto_CTCF = 300*300 - 300*100   = 60,000    Cyto_Mean = 200
    NucCyto_Ratio = 400 / 200 = 2
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from cellquant.core.quantification.ctcf import calculate_ctcf_vectorized
from cellquant.core.quantification.regions import region_measurements
from tests import analysis_synthetic as syn

ALL_KEYS = {"Nuc_Area", "Nuc_CTCF", "Nuc_Mean", "Cyto_Area", "Cyto_CTCF", "Cyto_Mean", "NucCyto_Ratio",
            "has_nucleus"}


def _hand_cell():
    img = np.full((40, 40), 100.0)
    cells = np.zeros((40, 40), dtype=np.int32)
    nuc = np.zeros((40, 40), dtype=np.int32)
    cells[10:30, 10:30] = 1
    img[10:30, 10:30] = 300.0
    nuc[15:25, 15:25] = 1
    img[15:25, 15:25] = 500.0
    return img.astype(np.uint16), cells, nuc


LABELS = np.array([1])


def test_hand_computed_cell():
    img, cells, nuc = _hand_cell()
    m = region_measurements(img, cells, nuc, LABELS, 100.0, nuclear=True, cyto=True)
    assert set(m) == ALL_KEYS
    assert m["Nuc_Area"][0] == 100 and m["Cyto_Area"][0] == 300
    assert m["Nuc_CTCF"][0] == pytest.approx(100 * (500 - 100))
    assert m["Cyto_CTCF"][0] == pytest.approx(300 * (300 - 100))
    assert m["Nuc_Mean"][0] == pytest.approx(400.0) and m["Cyto_Mean"][0] == pytest.approx(200.0)
    assert m["NucCyto_Ratio"][0] == pytest.approx(2.0)
    assert m["has_nucleus"].tolist() == [True]


def test_only_the_flagged_regions_are_written():
    img, cells, nuc = _hand_cell()
    assert set(region_measurements(img, cells, nuc, LABELS, 100.0, nuclear=True)) == {
        "Nuc_Area", "Nuc_CTCF", "Nuc_Mean", "has_nucleus"}
    assert set(region_measurements(img, cells, nuc, LABELS, 100.0, cyto=True)) == {
        "Nuc_Area", "Cyto_Area", "Cyto_CTCF", "Cyto_Mean", "has_nucleus"}
    assert region_measurements(img, cells, nuc, LABELS, 100.0) == {}


def test_values_are_not_clamped_below_zero():
    img, cells, nuc = _hand_cell()
    m = region_measurements(img, cells, nuc, LABELS, 450.0, nuclear=True, cyto=True)
    assert m["Cyto_CTCF"][0] == pytest.approx(300 * (300 - 450))   # -45,000, kept
    assert m["Cyto_Mean"][0] == pytest.approx(-150.0)
    assert m["Nuc_CTCF"][0] == pytest.approx(100 * (500 - 450))
    assert np.isnan(m["NucCyto_Ratio"][0])                            # denominator not positive


def test_cell_without_nucleus_is_flagged_and_empty():
    img, cells, nuc = _hand_cell()
    cells[0:5, 0:5] = 2                                                # a second cell, no nucleus
    labels = np.array([1, 2])
    for nuclei in (nuc, None):
        m = region_measurements(img, cells, nuclei, labels, 100.0, nuclear=True, cyto=True)
        assert len(m["has_nucleus"]) == 2                              # the row is there
        assert m["has_nucleus"][1] == False                            # noqa: E712
        for k in ALL_KEYS - {"has_nucleus"}:
            assert np.isnan(m[k][1]), k
    m = region_measurements(img, cells, nuc, labels, 100.0, nuclear=True, cyto=True)
    assert m["has_nucleus"].tolist() == [True, False] and m["Nuc_Area"][0] == 100


def test_nucleus_covering_whole_cell_has_empty_cyto_and_ratio():
    img, cells, _ = _hand_cell()
    with np.errstate(all="raise"):
        m = region_measurements(img, cells, cells.copy(), LABELS, 100.0, nuclear=True, cyto=True)
    assert m["has_nucleus"].tolist() == [True]
    # Empty, like the mito column {marker}_CytoArea: there is no cytoplasm to measure.
    assert m["Nuc_Area"][0] == 400 and np.isnan(m["Cyto_Area"][0])
    assert np.isnan(m["Cyto_CTCF"][0]) and np.isnan(m["Cyto_Mean"][0]) and np.isnan(m["NucCyto_Ratio"][0])
    assert not np.isnan(m["Nuc_Mean"][0])


def test_ratio_empty_when_cyto_mean_not_positive():
    img, cells, nuc = _hand_cell()
    m = region_measurements(img, cells, nuc, LABELS, 300.0, nuclear=True, cyto=True)  # Cyto_Mean == 0
    assert m["Cyto_Mean"][0] == 0.0 and np.isnan(m["NucCyto_Ratio"][0])


def test_per_cell_background_is_used():
    img, cells, nuc = _hand_cell()
    m = region_measurements(img, cells, nuc, LABELS, 0.0, per_cell_backgrounds=np.array([100.0]),
                            nuclear=True, cyto=True)
    assert m["Nuc_CTCF"][0] == pytest.approx(40000.0) and m["Cyto_CTCF"][0] == pytest.approx(60000.0)


def test_cyto_ctcf_equals_mito_corrected_ctcf_before_clamp():
    rng = np.random.default_rng(7)
    cells = syn.cell_masks()
    nuc = syn.nuclear_masks()
    img = rng.integers(0, 3000, size=cells.shape).astype(np.float64) * 1.13
    labels = np.unique(cells)[1:]
    bg = 1700.0  # about the mean pixel: some corrected CTCFs are negative before the clamp
    r = calculate_ctcf_vectorized(img, cells, bg, "M", nuclear_masks=nuc, is_mitochondrial=True)
    m = region_measurements(img, cells, nuc, labels, bg, cyto=True)
    has = m["has_nucleus"]
    corrected_before_clamp = r.integrated_densities - r.areas * bg - r.nuclear_signal
    assert (corrected_before_clamp[has] < 0).any()
    np.testing.assert_allclose(m["Cyto_CTCF"][has], corrected_before_clamp[has], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(r.ctcf[has], np.maximum(0.0, m["Cyto_CTCF"][has]), rtol=1e-12, atol=1e-6)


# ── through the worker (synthetic experiment, Cellpose replaced) ──


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "my data"
    return syn.write_dataset(root), tmp_path / "my data_output"


@pytest.fixture
def fake_cellpose(monkeypatch):
    import cellquant.core.segmentation.cellpose_engine as ce

    syn.FakeEngine.created = []
    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    return syn.FakeEngine


def _request(**over):
    body = copy.deepcopy(syn.LEGACY_QUANT_PAGE_REQUEST)
    body.update(over)
    return body


def _runs(out):
    return json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]


def test_worker_request_without_region_fields_is_bit_identical(dataset):
    from pandas.testing import assert_frame_equal
    import pandas as pd
    from tests.test_analysis_regression import REFERENCE

    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request())
    assert_frame_equal(df.reset_index(drop=True), pd.read_parquet(REFERENCE / "quant_default.parquet"),
                       check_exact=True)
    assert not any("Nuc_" in c or "Cyto_" in c for c in df.columns) and "has_nucleus" not in df.columns
    run = _runs(out)[-1]
    assert run["nuclear_quant_markers"] == [] and run["cyto_quant_markers"] == []


def test_worker_region_columns(dataset, fake_cellpose):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(nuclear_quant_markers=["Green"],
                                                 cyto_quant_markers=["Green", "Red"]))
    for col in ("Green_Nuc_Area", "Green_Nuc_CTCF", "Green_Nuc_Mean", "Green_Cyto_Area", "Green_Cyto_CTCF",
                "Green_Cyto_Mean", "Green_NucCyto_Ratio", "Red_Nuc_Area", "Red_Cyto_Area", "Red_Cyto_CTCF",
                "Red_Cyto_Mean", "has_nucleus"):
        assert col in df.columns, col
    for col in ("Red_Nuc_CTCF", "Red_Nuc_Mean", "Red_NucCyto_Ratio"):
        assert col not in df.columns, col
    assert "Green_MCF" in df.columns  # an ordinary marker keeps its whole-cell MCF
    row = df.set_index(["Condition", "ImageSet", "CellID"]).loc[("ctrl", "img 01", 1)]
    assert row["has_nucleus"]
    assert row["Green_Nuc_Area"] + row["Green_Cyto_Area"] == row["Area"]
    assert [m["model_type"] for m in fake_cellpose.created] == ["nuclei"]  # one nuclei source


def test_worker_refuses_region_markers_without_a_nuclear_channel(dataset, fake_cellpose):
    conditions, out = dataset
    for c in conditions.values():
        c["nuclear_suffix"] = None
    session = syn.quant_session(conditions, out)
    session.channel_config["nuclear_suffix"] = None
    from cellquant.tasks.worker import run_quantification_task

    with pytest.raises(RuntimeError, match="nuclear channel"):
        run_quantification_task(syn.new_task("quantification"), syn.fake_queue(), session,
                                _request(cyto_quant_markers=["Green"]))
    assert session.results_df is None


def test_run_record_lists_region_markers_and_nuclei_source(dataset, fake_cellpose):
    conditions, out = dataset
    syn.run_quant(conditions, out, _request(nuclear_quant_markers=["Red"], cyto_quant_markers=["Red"]))
    run = _runs(out)[-1]
    assert run["nuclear_quant_markers"] == ["Red"] and run["cyto_quant_markers"] == ["Red"]
    src = run["images"]["ctrl/img 01"]["nuclei_source"]
    assert src["source"] == "automatic" and src["used"] == "cpsam"  # the model actually loaded
    assert run["nuclei_for_mito_correction"] is None                 # no mitochondrial marker


def test_mito_and_region_markers_share_one_nuclei_pass(dataset, fake_cellpose):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(mitochondrial_markers=["Green"], cyto_quant_markers=["Green"]))
    assert [m["model_type"] for m in fake_cellpose.created] == ["nuclei"]
    corrected = df["mito_corrected"].to_numpy()
    np.testing.assert_allclose(df["Green_CTCF"][corrected],
                               np.maximum(0, df["Green_Cyto_CTCF"][corrected]), rtol=1e-12)
    assert (df["has_nucleus"] == df["mito_corrected"]).all()


def test_region_columns_get_no_outlier_flags_of_their_own(dataset, fake_cellpose):
    """Outlier flagging is unchanged: per condition, on each marker's whole-cell CTCF only."""
    conditions, out = dataset
    plain = syn.run_quant(conditions, out, _request())
    df = syn.run_quant(conditions, out, _request(nuclear_quant_markers=["Red"], cyto_quant_markers=["Red"]))
    flags = sorted(c for c in df.columns if c.startswith("is_outlier_"))
    assert flags == sorted(c for c in plain.columns if c.startswith("is_outlier_"))
    for c in flags:
        assert (df[c].to_numpy() == plain[c].to_numpy()).all(), c
