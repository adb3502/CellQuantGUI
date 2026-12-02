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


# ── Defect 5: say which model really ran (legacy names load Cellpose-SAM) ──


def test_legacy_model_names_are_reported_as_cellpose_sam():
    from cellquant.core.segmentation.model_names import model_actually_used

    for name, shown in [("cyto3", "Cyto3"), ("cyto2", "Cyto2"), ("nuclei", "Nuclei"), ("tissuenet_cp3", "TissueNet")]:
        info = model_actually_used(name)
        assert info["used"] == "cpsam" and info["substituted"]
        assert info["label"] == f"Cellpose-SAM (was: {shown})"
    assert model_actually_used("cpsam") == {
        "requested": "cpsam", "used": "cpsam", "label": "Cellpose-SAM", "substituted": False}


def test_fine_tuned_models_are_reported_by_name_or_as_missing(tmp_path):
    from cellquant.core.segmentation.model_names import model_actually_used

    weights = tmp_path / "my models" / "senescent_v2" / "model"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    info = model_actually_used("senescent_v2", str(weights))
    assert info["label"] == "senescent_v2 (fine-tuned)" and not info["substituted"]
    gone = model_actually_used("senescent_v2", str(tmp_path / "gone" / "model"))
    assert gone["used"] == "cpsam" and gone["substituted"]


def test_a_saved_cyto3_setting_runs_unchanged_and_says_cellpose_sam(dataset, monkeypatch, capsys):
    import json

    import numpy as np

    from tests.test_analysis_regression import REFERENCE

    conditions, out = dataset
    session, result = syn.run_seg(monkeypatch, conditions, out, {**syn.LEGACY_SEG_REQUEST, "model_type": "cyto3"})
    # run unchanged: the engine is still asked for the saved name, masks as before
    assert syn.FakeEngine.created[0]["model_type"] == "cyto3"
    expected = np.load(REFERENCE / "seg_default.npz")
    np.testing.assert_array_equal(np.load(session.get_mask_path("ctrl", "img 01")), expected["ctrl/img 01/cells"])
    # and honest everywhere it is reported
    assert result["model_used"] == "Cellpose-SAM (was: Cyto3)"
    log = capsys.readouterr().out
    assert "Cellpose-SAM (was: Cyto3)" in log and "not in the installed Cellpose" in log
    assert "Nucleus preview: Cellpose-SAM (was: Nuclei) on the nuclear channel" in log
    meta = json.loads((out / "results" / "models_used.json").read_text(encoding="utf-8"))
    seg = meta["segmentation"]
    assert seg["model"]["used"] == "cpsam" and seg["model"]["requested"] == "cyto3"
    assert seg["per_condition"] == {"ctrl": "Cellpose-SAM (was: Cyto3)", "drug": "Cellpose-SAM (was: Cyto3)"}
    assert seg["nucleus_preview"]["label"] == "Cellpose-SAM (was: Nuclei)"


def test_the_mito_nuclei_pass_is_labelled_as_cellpose_sam(dataset, monkeypatch, capsys):
    import json

    import cellquant.core.segmentation.cellpose_engine as ce

    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    conditions, out = dataset
    plain = syn.run_quant(conditions, out, _request())
    corrected = syn.run_quant(conditions, out, {**_request(), "mitochondrial_markers": ["Green"]})
    log = capsys.readouterr().out
    assert "Finding nuclei for mito correction: Cellpose-SAM (was: Nuclei) on the nuclear channel w1" in log
    meta = json.loads((out / "results" / "models_used.json").read_text(encoding="utf-8"))
    assert meta["nuclei_for_mito_correction"]["used"] == "cpsam"
    # the correction itself is unchanged: green loses its in-nucleus signal, red is untouched
    a, b = (d.set_index(["Condition", "ImageSet", "CellID"]) for d in (plain, corrected))
    assert (b.Green_CTCF <= a.Green_CTCF).all()
    assert (b.Green_CTCF < a.Green_CTCF).sum() == len(a) - 3  # cell 6 (no nucleus) in each image stays
    assert (b.Red_CTCF == a.Red_CTCF).all()
