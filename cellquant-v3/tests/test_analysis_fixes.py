"""The 2026-12 analysis fixes (docs/analysis-changes-2026-12.md), one section per defect.

All on the synthetic experiment of tests/analysis_synthetic.py, in a temp folder
whose path has a space; Cellpose is never loaded.
"""
from __future__ import annotations

import copy

import pytest

from tests import analysis_synthetic as syn


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "my data"
    return syn.write_dataset(root), tmp_path / "my data_output"


def _request(**qc):
    """A quantification body as the fixed app sends it: every box unticked unless given."""
    body = copy.deepcopy(syn.LEGACY_QUANT_PAGE_REQUEST)
    body["qc_filters"] = {
        "enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
        "area_iqr_factor": 1.5, "min_solidity": 0.80, "max_eccentricity": 0.90,
        "min_circularity": 0.40, "max_aspect_ratio": 3.0,
        "use_area_iqr": False, "use_solidity": False, "use_eccentricity": False,
        "use_circularity": False, "use_aspect_ratio": False,
        **qc,
    }
    return body


def _cells(df, cond="ctrl", base="img 01"):
    return sorted(df[(df.Condition == cond) & (df.ImageSet == base)].CellID.tolist())


# ── Defect 2: a ticked filter applies at the value shown ──────────────────


def test_eccentricity_ticked_at_its_starting_value_removes_the_elongated_cell(dataset):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_eccentricity=True))
    # cell 4 has eccentricity 0.954 > 0.90; cell 8 touches the border
    assert _cells(df) == [1, 2, 3, 5, 6, 7, 9, 10]


def test_aspect_ratio_ticked_at_its_starting_value_removes_the_elongated_cell(dataset):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_aspect_ratio=True))
    assert _cells(df) == [1, 2, 3, 5, 6, 7, 9, 10]  # cell 4: aspect ratio 3.35 > 3.0


def test_solidity_ticked_applies_at_any_value(dataset):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_solidity=True, min_solidity=0.85))
    assert 5 not in _cells(df)  # the L-shaped cell: solidity 0.825


def test_unticked_filters_do_nothing_whatever_their_value(dataset):
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(max_eccentricity=0.1, max_aspect_ratio=1.01))
    assert _cells(df) == [1, 2, 3, 4, 5, 6, 7, 9, 10]


def test_the_fixed_apps_unticked_body_reproduces_the_reference(dataset):
    import pandas as pd
    from pandas.testing import assert_frame_equal

    from tests.test_analysis_regression import REFERENCE

    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request())
    assert_frame_equal(df.reset_index(drop=True), pd.read_parquet(REFERENCE / "quant_default.parquet"),
                       check_exact=True)


def test_a_ticked_filter_without_a_value_is_refused(dataset):
    conditions, out = dataset
    with pytest.raises(ValueError, match="min_circularity"):
        syn.run_quant(conditions, out, _request(use_circularity=True, min_circularity=None))


def test_the_api_schema_carries_the_checkboxes_to_the_worker():
    from cellquant.api.schemas.quantification import QCFilterParams
    from cellquant.tasks.worker import qc_config_from_request

    ticked = QCFilterParams(min_solidity=0.80, use_solidity=True).model_dump()
    assert qc_config_from_request(ticked).min_solidity == 0.80
    unticked = QCFilterParams(min_solidity=0.80, use_solidity=False).model_dump()
    assert qc_config_from_request(unticked).min_solidity is None
    # an older client (no use_* fields) keeps its old meaning
    legacy = QCFilterParams(min_solidity=0.80, max_eccentricity=0.7).model_dump()
    cfg = qc_config_from_request(legacy)
    assert cfg.min_solidity is None and cfg.max_eccentricity == 0.7


# ── Defect 1: the Area Filter (IQR factor) removes cells outside the fences ──


def test_area_filter_removes_cells_outside_the_iqr_fences(dataset):
    # areas 9..709 px; at 1.5 the fences are [1, 402] px: only the 709 px cell (7) goes
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_area_iqr=True, area_iqr_factor=1.5))
    assert _cells(df) == [1, 2, 3, 4, 5, 6, 9, 10]


def test_a_smaller_iqr_factor_is_stricter(dataset):
    # at 0.5 the fences are [61, 288] px: the 9 px cell (6) and the 709 px cell (7) go
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_area_iqr=True, area_iqr_factor=0.5))
    assert _cells(df) == [1, 2, 3, 4, 5, 9, 10]


def test_area_filter_unticked_or_from_an_older_client_does_nothing(dataset):
    conditions, out = dataset
    assert 7 in _cells(syn.run_quant(conditions, out, _request(use_area_iqr=False, area_iqr_factor=0.5)))
    legacy = copy.deepcopy(syn.LEGACY_QUANT_PAGE_REQUEST)
    legacy["qc_filters"]["area_iqr_factor"] = 0.5  # what the old page sent when the box was ticked
    assert 7 in _cells(syn.run_quant(conditions, out, legacy))


def test_area_filter_counts_its_rejections_and_skips_tiny_samples():
    import numpy as np

    from cellquant.core.quantification.qc_filters import QCFilterConfig, apply_qc_filters

    cfg = QCFilterConfig(remove_border_objects=False, area_iqr_factor=0.5)
    _, _, counts = apply_qc_filters(syn.cell_masks(), cfg)
    assert (counts["area_small"], counts["area_large"], counts["total_kept"]) == (1, 1, 8)
    # fewer than four cells: quartiles mean nothing, nothing is removed
    three = np.where(np.isin(syn.cell_masks(), [1, 6, 7]), syn.cell_masks(), 0)
    _, _, counts = apply_qc_filters(three, cfg)
    assert counts["total_rejected"] == 0
    # the default configuration (used by BatchPipeline) leaves the area filter off
    assert QCFilterConfig().area_iqr_factor is None


# ── Defect 3: batch size is accepted from older clients and ignored ───────


def test_segmentation_request_accepts_batch_size_but_does_not_pass_it_on(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from cellquant.api.routers import segmentation as router
    from cellquant.api.schemas.segmentation import SegmentationRequest

    submitted = {}
    queue = SimpleNamespace(submit=lambda **kw: submitted.update(kw) or "task-1")
    monkeypatch.setattr(router, "get_session", lambda sid: SimpleNamespace(id=sid))
    monkeypatch.setattr(router, "get_task_queue", lambda: queue)

    resp = asyncio.run(router.start_segmentation(SegmentationRequest(session_id="s", batch_size=16)))
    assert resp.task_id == "task-1"
    assert "batch_size" not in submitted["seg_params"]


def test_batch_size_never_changed_the_masks(dataset, monkeypatch, tmp_path):
    import numpy as np

    conditions, _ = dataset
    masks = []
    for batch in (1, 32):
        session, _ = syn.run_seg(monkeypatch, conditions, tmp_path / f"out {batch}",
                                 {**syn.LEGACY_SEG_REQUEST, "batch_size": batch})
        masks.append(np.load(session.get_mask_path("ctrl", "img 01")))
    np.testing.assert_array_equal(masks[0], masks[1])


# ── Defect 7: JC-1 in a quantification request runs, and the ratio is right ──


def _jc1_experiment(root):
    """One 30x30 two-channel image, flat background 100, three 8x8 cells (64 px).

    cell 1: red 300, green 200 -> CTCF red 64*200 = 12800, green 64*100 = 6400, ratio 2.0
    cell 2: red 150, green 250 -> CTCF red 64*50  =  3200, green 64*150 = 9600, ratio 1/3
    cell 3: red 100, green 180 -> CTCF red 0 (at background): must be removed before the ratio
    """
    import numpy as np
    import tifffile

    masks = np.zeros((30, 30), dtype=np.int32)
    red = np.full((30, 30), 100, dtype=np.uint16)
    green = np.full((30, 30), 100, dtype=np.uint16)
    for label, (r, c), (rv, gv) in [(1, (3, 3), (300, 200)), (2, (3, 18), (150, 250)), (3, (18, 10), (100, 180))]:
        masks[r:r + 8, c:c + 8] = label
        red[r:r + 8, c:c + 8] = rv
        green[r:r + 8, c:c + 8] = gv
    folder = root / "jc1 cond"
    folder.mkdir(parents=True)
    tifffile.imwrite(folder / "well A1_red.tif", red)
    tifffile.imwrite(folder / "well A1_green.tif", green)
    conditions = {"jc1 cond": {"name": "jc1 cond", "path": str(folder), "image_sets": {
        "well A1": {"red": str(folder / "well A1_red.tif"), "green": str(folder / "well A1_green.tif")}}}}
    return conditions, {"jc1 cond": {"well A1": masks}}


def test_jc1_request_runs_end_to_end_and_gives_the_hand_computed_ratio(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from cellquant.api.routers import quantification as router
    from cellquant.api.schemas.quantification import JC1Params, QuantificationRequest

    conditions, masks = _jc1_experiment(tmp_path / "jc1 data")
    session = syn.quant_session(conditions, tmp_path / "jc1 data_output", masks)
    submitted = {}
    queue = SimpleNamespace(submit=lambda **kw: submitted.update(kw) or "task-1")
    monkeypatch.setattr(router, "get_session", lambda sid: session)
    monkeypatch.setattr(router, "get_task_queue", lambda: queue)

    req = QuantificationRequest(
        session_id="s", marker_suffixes=["red", "green"], marker_names=["Red", "Green"],
        manual_background_value=100.0, use_gpu=False,
        jc1=JC1Params(enabled=True, red_marker="Red", green_marker="Green"),
    )
    asyncio.run(router.start_quantification(req))
    submitted["fn"](syn.new_task("quantification"), syn.fake_queue(), session, submitted["quant_params"])

    df = session.results_df.set_index("CellID")
    assert sorted(df.index) == [1, 2]  # cell 3 (red CTCF 0) removed before the ratio
    assert df.loc[1, "Red_CTCF"] == 12800 and df.loc[1, "Green_CTCF"] == 6400
    assert df.loc[1, "JC1_Ratio"] == pytest.approx(2.0, rel=1e-12)
    assert df.loc[2, "JC1_Ratio"] == pytest.approx(3200 / 9600, rel=1e-12)
    assert df["jc1_valid"].all()


def test_jc1_off_leaves_the_table_alone(tmp_path):
    conditions, masks = _jc1_experiment(tmp_path / "jc1 data")
    body = {**syn.LEGACY_QUANT_PAGE_REQUEST, "marker_suffixes": ["red", "green"],
            "marker_names": ["Red", "Green"], "manual_background_value": 100.0, "jc1": None}
    df = syn.run_quant(conditions, tmp_path / "out", body, masks)
    assert sorted(df.CellID) == [1, 2, 3] and "JC1_Ratio" not in df.columns


# ── Defect 8: preprocessing takes image files, and says so when given a folder ──


def _configure_preprocessing(monkeypatch, dark=(), flat=()):
    import asyncio
    from types import SimpleNamespace

    from cellquant.api.routers import experiments as router
    from cellquant.api.schemas.experiments import PreprocessingRequest

    session = SimpleNamespace(dark_master=None, flat_norm=None)
    monkeypatch.setattr(router, "get_session", lambda sid: session)
    resp = asyncio.run(router.configure_preprocessing(
        "s", PreprocessingRequest(dark_frame_paths=list(dark), flat_field_paths=list(flat))))
    return session, resp


def test_a_dark_frame_file_loads(tmp_path, monkeypatch):
    import numpy as np
    import tifffile

    folder = tmp_path / "calib frames"
    folder.mkdir()
    tifffile.imwrite(folder / "dark 1.tif", np.full((8, 8), 90, dtype=np.uint16))
    session, resp = _configure_preprocessing(monkeypatch, dark=[str(folder / "dark 1.tif")])
    assert resp["has_dark"] and resp["warnings"] == []
    assert float(session.dark_master.mean()) == 90.0


def test_a_folder_is_refused_with_a_clear_message(tmp_path, monkeypatch):
    folder = tmp_path / "calib frames"
    folder.mkdir()
    session, resp = _configure_preprocessing(monkeypatch, dark=[str(folder)], flat=[str(folder)])
    assert not resp["has_dark"] and not resp["has_flat"]
    assert session.dark_master is None and session.flat_norm is None
    assert len(resp["warnings"]) == 2
    for w in resp["warnings"]:
        assert "is a folder" in w and "image file" in w and str(folder) in w
