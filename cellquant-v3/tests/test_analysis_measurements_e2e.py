"""End to end (plan 2026-12-04, Task 6): a synthetic two-condition project with
a nuclear channel (w1), one mitochondrial marker (Green) and one marker
ticked Nucleus and Cytoplasm (Red), run through the real worker with the
request the app sends (Cellpose replaced by a deterministic stub).

Hand check, ctrl / "img 01" / cell 1 (a disc of radius 8: A = 197 pixels;
its nucleus a disc of radius 3: A_n = 29), background b = 106 (Voronoi, the
method "auto" picks here; measured away from every segmented object, as the
app asks; the border cell 8 removed by QC is far from cell 1, so b is the same
under the old rule), Red pixels: I = 239,548 over the cell,
I_n = 35,258 over the nucleus:

    Red_Nuc_CTCF  = 35,258 - 29*106              =  32,184     Nuc_Mean  = 32,184/29   = 1,109.79...
    Red_Cyto_CTCF = (239,548 - 35,258) - 168*106 = 186,482     Cyto_Mean = 186,482/168 = 1,110.01...
    Green (mitochondrial): CTCF 31,903 after correction, MCF_Cyto = 31,903 / 168 = 189.90...
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from tests import analysis_synthetic as syn

# The request both Run buttons send (quantRunChoices + the QC panel's starting state).
APP_REQUEST = {
    **copy.deepcopy(syn.LEGACY_QUANT_PAGE_REQUEST),
    "qc_filters": {"enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
                   "area_iqr_factor": 1.5, "use_area_iqr": False, "min_solidity": 0.8, "use_solidity": False,
                   "max_eccentricity": 0.9, "use_eccentricity": False, "min_circularity": 0.4,
                   "use_circularity": False, "max_aspect_ratio": 3.0, "use_aspect_ratio": False},
    "mitochondrial_markers": ["Green"],
    "nuclear_quant_markers": ["Red"],
    "cyto_quant_markers": ["Red"],
    "background_scope": "all_objects",
}

COLUMNS = [
    "Condition", "SegmentationType", "ImageSet", "CellID", "Area", "x_centroid", "y_centroid", "circularity",
    "solidity", "eccentricity", "perimeter", "aspect_ratio", "is_border",
    "Green_CTCF", "Green_IntegratedDensity", "Green_MeanIntensity", "Green_Background", "Green_MCF_Cyto",
    "Green_CytoArea", "Green_CTCF_sigma", "Green_MinIntensity", "Green_MaxIntensity", "Green_StdIntensity",
    "Green_NuclearSignal",
    "Red_CTCF", "Red_IntegratedDensity", "Red_MeanIntensity", "Red_Background", "Red_MCF", "Red_CTCF_sigma",
    "Red_MinIntensity", "Red_MaxIntensity", "Red_StdIntensity", "Red_Nuc_Area", "Red_Nuc_CTCF", "Red_Nuc_Mean",
    "Red_Cyto_Area", "Red_Cyto_CTCF", "Red_Cyto_Mean", "Red_NucCyto_Ratio",
    "is_saturated", "is_dim", "mito_corrected", "has_nucleus", "background_method",
    "is_outlier_area", "is_outlier_Green", "is_outlier_Red",
]


@pytest.fixture
def project(tmp_path, monkeypatch):
    import cellquant.core.segmentation.cellpose_engine as ce

    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    root = tmp_path / "my data"
    return syn.write_dataset(root), tmp_path / "my data_output"


def _run(project):
    conditions, out = project
    return syn.run_quant(conditions, out, copy.deepcopy(APP_REQUEST))


def test_the_app_request_gives_the_designed_columns_and_hand_computed_values(project):
    conditions, out = project
    df = _run(project)
    assert list(df.columns) == COLUMNS
    assert sorted(df["Condition"].unique()) == ["ctrl", "drug"]

    row = df.set_index(["Condition", "ImageSet", "CellID"]).loc[("ctrl", "img 01", 1)]
    assert row["background_method"] == "voronoi" and row["Red_Background"] == 106.0
    assert row["Area"] == 197 and row["Red_Nuc_Area"] == 29 and row["Red_Cyto_Area"] == 168
    assert row["Red_Nuc_CTCF"] == 32184.0 and row["Red_Cyto_CTCF"] == 186482.0
    assert row["Red_Nuc_Mean"] == pytest.approx(32184 / 29, rel=1e-15)
    assert row["Red_Cyto_Mean"] == pytest.approx(186482 / 168, rel=1e-15)
    assert row["Red_NucCyto_Ratio"] == pytest.approx((32184 / 29) / (186482 / 168), rel=1e-15)
    assert row["Green_CTCF"] == 31903.0 and row["Green_CytoArea"] == 168
    assert row["Green_MCF_Cyto"] == pytest.approx(31903 / 168, rel=1e-15)
    assert row["has_nucleus"] and row["mito_corrected"]

    # the same sums straight from the pixels, without the engine's helpers
    red = syn.channel_image("w3", shift=0).astype(np.float64)
    cell = syn.cell_masks(0) == 1
    nucleus = cell & (syn.nuclear_masks(0) > 0)
    assert (cell.sum(), nucleus.sum(), red[cell].sum(), red[nucleus].sum()) == (197, 29, 239548.0, 35258.0)

    # cell 6 (no nucleus): flagged, values empty, row kept
    six = df[(df.CellID == 6)]
    assert len(six) == 3 and not six["has_nucleus"].any() and not six["mito_corrected"].any()
    for col in ("Red_Nuc_Area", "Red_Nuc_CTCF", "Red_Nuc_Mean", "Red_Cyto_Area", "Red_Cyto_CTCF",
                "Red_Cyto_Mean", "Red_NucCyto_Ratio", "Green_MCF_Cyto", "Green_CytoArea"):
        assert six[col].isna().all(), col


def test_the_run_record_names_the_rules(project):
    conditions, out = project
    _run(project)
    run = json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"][-1]
    assert run["mitochondrial_markers"] == ["Green"]
    assert run["background_scope"] == "all_objects"
    assert run["nuclear_quant_markers"] == ["Red"] and run["cyto_quant_markers"] == ["Red"]
    from cellquant.tasks.worker import MEASUREMENT_RULES
    assert run["measurement_rules"] == MEASUREMENT_RULES
    assert run["images"]["drug/img 01"]["nuclei_source"]["source"] == "automatic"


def test_a_second_identical_run_is_bit_identical(project):
    first = _run(project)
    second = _run(project)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
