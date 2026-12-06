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
    # 9 non-edge cells of 9..709 px; at 1.5 the fences are [1, 409.5] px: only the 709 px cell (7) goes
    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request(use_area_iqr=True, area_iqr_factor=1.5))
    assert _cells(df) == [1, 2, 3, 4, 5, 6, 9, 10]


def test_a_smaller_iqr_factor_is_stricter(dataset):
    # at 0.5 the fences are [76.5, 298.5] px: the 9 px cell (6) and the 709 px cell (7) go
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


# ── Review I6: fences come from the cells that pass border removal and the shape filters ──


def test_area_fences_use_only_the_cells_that_pass_border_and_shape_filters(monkeypatch):
    from cellquant.core.quantification import qc_filters
    from cellquant.core.quantification.qc_filters import QCFilterConfig, apply_qc_filters

    seen = []
    real = qc_filters.auto_area_thresholds
    monkeypatch.setattr(qc_filters, "auto_area_thresholds",
                        lambda areas, k: seen.append(sorted(areas.tolist())) or real(areas, k))
    cfg = QCFilterConfig(remove_border_objects=True, max_eccentricity=0.9, area_iqr_factor=0.5)
    _, _, counts = apply_qc_filters(syn.cell_masks(), cfg)
    # cell 8 (edge, 63 px) and cell 4 (eccentric, 243 px) are not part of the fences
    assert seen == [[9.0, 113.0, 132.0, 149.0, 197.0, 197.0, 253.0, 709.0]]
    # fences [85.4, 252.9]: cells 6 (9 px) small; 2 (253 px) and 7 (709 px) large.
    # Only cells the other filters kept can be counted by the fences.
    assert (counts["border"], counts["eccentricity"], counts["area_small"], counts["area_large"]) == (1, 1, 1, 2)
    assert counts["total_rejected"] == 5


def test_area_filter_skip_for_fewer_than_four_cells_is_logged(tmp_path, capsys):
    import numpy as np

    conditions = syn.write_dataset(tmp_path / "my data")
    masks = syn.all_masks()
    m = masks["ctrl"]["img 01"]
    masks["ctrl"]["img 01"] = np.where(np.isin(m, [1, 2, 3]), m, 0)
    df = syn.run_quant(conditions, tmp_path / "out", _request(use_area_iqr=True), masks)
    log = capsys.readouterr().out
    assert "Area filter skipped for ctrl/img 01: 3 cells" in log
    assert _cells(df) == [1, 2, 3]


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


def test_segmentation_never_hands_batch_size_to_cellpose(dataset, monkeypatch):
    """The worker calls segment_single, which has no batch size: the setting cannot reach a run."""
    import inspect

    from cellquant.core.segmentation.cellpose_engine import CellposeEngine

    assert "batch_size" not in inspect.signature(CellposeEngine.segment_single).parameters
    calls = []

    class Spy(syn.FakeEngine):
        def segment_single(self, image, **kw):
            calls.append(kw)
            return super().segment_single(image, **kw)

    import cellquant.core.segmentation.cellpose_engine as ce
    conditions, out = dataset
    monkeypatch.setattr(syn, "FakeEngine", Spy)
    syn.run_seg(monkeypatch, conditions, out, {**syn.LEGACY_SEG_REQUEST, "batch_size": 32})
    assert ce.CellposeEngine is Spy and calls and all("batch_size" not in kw for kw in calls)


# ── Defect 7: JC-1 in a quantification request runs, and the ratio is right ──


def _jc1_experiment(root):
    """One 30x30 two-channel image, flat background 100, three 8x8 cells (64 px).

    cell 1: red 300, green 200 -> CTCF red 64*200 = 12800, green 64*100 = 6400, ratio 2.0
    cell 2: red 150, green 250 -> CTCF red 64*50  =  3200, green 64*150 = 9600, ratio 1/3
    cell 3: red 100, green 180 -> CTCF red 0 (at background): must be removed before the ratio
    cell 4: red 220, green 100 -> CTCF green 0 (at background): must be removed too
    cell 5: 6x6 = 36 px (< 50), red 300, green 200: removed as debris
    """
    import numpy as np
    import tifffile

    masks = np.zeros((30, 30), dtype=np.int32)
    red = np.full((30, 30), 100, dtype=np.uint16)
    green = np.full((30, 30), 100, dtype=np.uint16)
    for label, (r, c), size, (rv, gv) in [(1, (3, 3), 8, (300, 200)), (2, (3, 18), 8, (150, 250)),
                                          (3, (18, 3), 8, (100, 180)), (4, (18, 18), 8, (220, 100)),
                                          (5, (20, 12), 6, (300, 200))]:
        masks[r:r + size, c:c + size] = label
        red[r:r + size, c:c + size] = rv
        green[r:r + size, c:c + size] = gv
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
    result = submitted["fn"](syn.new_task("quantification"), syn.fake_queue(), session,
                             submitted["quant_params"])

    df = session.results_df.set_index("CellID")
    # cells 3 (red CTCF 0), 4 (green CTCF 0) and 5 (36 px) removed before the ratio
    assert sorted(df.index) == [1, 2]
    assert result["jc1_removed"] == 3
    assert df.loc[1, "Red_CTCF"] == 12800 and df.loc[1, "Green_CTCF"] == 6400
    assert df.loc[1, "JC1_Ratio"] == pytest.approx(2.0, rel=1e-12)
    assert df.loc[2, "JC1_Ratio"] == pytest.approx(3200 / 9600, rel=1e-12)
    assert df["JC1_Ratio"].notna().all() and (df["JC1_Ratio"] > 0).all()


def test_jc1_off_leaves_the_table_alone(tmp_path):
    conditions, masks = _jc1_experiment(tmp_path / "jc1 data")
    body = {**syn.LEGACY_QUANT_PAGE_REQUEST, "marker_suffixes": ["red", "green"],
            "marker_names": ["Red", "Green"], "manual_background_value": 100.0, "jc1": None}
    df = syn.run_quant(conditions, tmp_path / "out", body, masks)
    assert sorted(df.CellID) == [1, 2, 3, 4, 5] and "JC1_Ratio" not in df.columns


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
    (seg,) = json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]
    assert seg["model"]["used"] == "cpsam" and seg["model"]["requested"] == "cyto3"
    assert {k: v["model"] for k, v in seg["images"].items()} == {
        k: "Cellpose-SAM (was: Cyto3)" for k in ("ctrl/img 01", "ctrl/img 02", "drug/img 01")}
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
    runs = json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]
    assert runs[-1]["nuclei_for_mito_correction"]["used"] == "cpsam"
    # green loses its in-nucleus signal, red is untouched
    a, b = (d.set_index(["Condition", "ImageSet", "CellID"]) for d in (plain, corrected))
    assert (b.Green_CTCF <= a.Green_CTCF).all()
    assert (b.Green_CTCF < a.Green_CTCF).sum() == len(a) - 3  # cell 6 (no nucleus) in each image stays
    assert (b.Red_CTCF == a.Red_CTCF).all()


# ── Review C1: the mito correction subtracts the nucleus's background-corrected signal ──


def _mito_cell():
    """One 20x20 cell (A = 400) on a flat background of 100; inside it a 6x6
    nucleus (A_n = 36) at 500 and cytoplasm (A_c = 364) at 300.

    whole-cell CTCF           = 364*300 + 36*500 - 400*100 = 87,200
    true cytoplasmic CTCF     = 364*300 - 364*100          = 72,800
    nucleus CTCF (subtracted) = 36*500  - 36*100           = 14,400
    old (raw) subtraction     = 87,200 - 36*500            = 69,200  (low by A_n*b = 3,600)
    """
    import numpy as np

    img = np.full((40, 40), 100.0)
    cells = np.zeros((40, 40), dtype=np.int32)
    nuclei = np.zeros((40, 40), dtype=np.int32)
    cells[10:30, 10:30] = 1
    img[10:30, 10:30] = 300.0
    nuclei[17:23, 17:23] = 1
    img[17:23, 17:23] = 500.0
    return img.astype(np.uint16), cells, nuclei


def test_mito_correction_leaves_the_true_cytoplasmic_signal():
    from cellquant.core.quantification.ctcf import calculate_ctcf_vectorized

    img, cells, nuclei = _mito_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TOM20", nuclear_masks=nuclei, is_mitochondrial=True)
    assert r.ctcf[0] == 72800.0
    assert r.nuclear_signal[0] == 14400.0
    assert r.mito_corrected.tolist() == [True]
    d = r.to_dict()
    assert d["TOM20_NuclearSignal"].tolist() == [14400.0]
    # Owner decision 2026-12-04: a corrected cell's MCF divides by the cytoplasm
    # area, in its own column; the whole-cell MCF is not written for this marker.
    assert "TOM20_MCF" not in d
    assert d["TOM20_CytoArea"][0] == 364 and d["TOM20_MCF_Cyto"][0] == 72800.0 / 364


def test_mito_correction_uses_each_cells_own_background():
    import numpy as np

    from cellquant.core.quantification.ctcf import calculate_ctcf_vectorized

    img, cells, nuclei = _mito_cell()
    r = calculate_ctcf_vectorized(img, cells, 0.0, "TOM20", per_cell_backgrounds=np.array([100.0]),
                                  nuclear_masks=nuclei, is_mitochondrial=True)
    assert r.ctcf[0] == 72800.0 and r.nuclear_signal[0] == 14400.0


def test_a_cell_without_a_nucleus_is_flagged_uncorrected():
    import numpy as np

    from cellquant.core.quantification.ctcf import calculate_ctcf_vectorized

    img, cells, _ = _mito_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TOM20", nuclear_masks=np.zeros_like(cells),
                                  is_mitochondrial=True)
    assert r.ctcf[0] == 87200.0 and r.nuclear_signal[0] == 0.0
    assert r.mito_corrected.tolist() == [False]
    # no nuclear mask at all (nuclear channel missing): same, never silently "corrected"
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TOM20", nuclear_masks=None, is_mitochondrial=True)
    assert r.mito_corrected.tolist() == [False] and r.to_dict()["TOM20_NuclearSignal"].tolist() == [0.0]


def test_mito_columns_in_the_results_table_and_zero_nuclei_warned(dataset, monkeypatch, capsys):
    from types import SimpleNamespace

    import numpy as np

    import cellquant.core.segmentation.cellpose_engine as ce

    class NoNuclei(syn.FakeEngine):
        def segment_single(self, image, **kw):
            m = np.zeros(np.shape(image)[-2:], dtype=np.int32)
            return SimpleNamespace(masks=m, n_cells=0)

    monkeypatch.setattr(ce, "CellposeEngine", NoNuclei)
    conditions, out = dataset
    df = syn.run_quant(conditions, out, {**_request(), "mitochondrial_markers": ["Green"]})
    log = capsys.readouterr().out
    assert "0 nuclei found" in log and "NOT corrected" in log
    assert not df["mito_corrected"].any()
    assert (df["Green_NuclearSignal"] == 0).all()
    assert "Red_NuclearSignal" not in df.columns  # only the marker flagged as mitochondrial


def test_mito_correction_in_a_run_matches_the_algebra(dataset, monkeypatch):
    import numpy as np

    import cellquant.core.segmentation.cellpose_engine as ce

    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    conditions, out = dataset
    plain = syn.run_quant(conditions, out, _request()).set_index(["Condition", "ImageSet", "CellID"])
    df = syn.run_quant(conditions, out, {**_request(), "mitochondrial_markers": ["Green"]})
    df = df.set_index(["Condition", "ImageSet", "CellID"])
    # corrected CTCF = whole-cell CTCF - recorded nuclear signal (clamped at 0)
    np.testing.assert_allclose(df.Green_CTCF, np.maximum(0, plain.Green_CTCF - df.Green_NuclearSignal))
    assert not df.loc[("ctrl", "img 01", 6), "mito_corrected"]  # no nucleus
    assert df.loc[("ctrl", "img 01", 1), "mito_corrected"]


# ── Review I3: a fine-tuned model records the base model really used ──


def test_finetune_records_the_base_model_actually_loaded(tmp_path, monkeypatch):
    import json

    import numpy as np
    from cellpose import models as cp_models
    from cellpose import train as cp_train

    from cellquant.core.segmentation import finetune

    loaded = []

    class FakeModel:
        def __init__(self, gpu=True, pretrained_model="cpsam"):
            loaded.append(pretrained_model)
            self.net = object()

    def fake_train_seg(net, save_path, **kw):
        return str(tmp_path / "lib" / "m" / "model"), [0.5, 0.25], [0.3]

    monkeypatch.setattr(cp_models, "CellposeModel", FakeModel)
    monkeypatch.setattr(cp_train, "train_seg", fake_train_seg)
    monkeypatch.setattr(finetune, "MODEL_LIBRARY", tmp_path / "my models")
    img = [np.zeros((8, 8))] * 2
    meta = finetune.run_finetune(img, img, base_model="cyto3", model_name="senescent v3", n_epochs=1)
    assert loaded == ["cyto3"]  # loading unchanged
    assert meta["base_model"] == "cpsam" and meta["base_model_requested"] == "cyto3"
    saved = json.loads((tmp_path / "my models" / "senescent v3" / "metadata.json").read_text())
    assert saved["base_model"] == "cpsam"


# ── Review I4: the run record is per image, timestamped and appended ──


def _runs(out):
    import json

    return json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]


def test_skip_existing_rerun_does_not_credit_old_masks_to_the_new_model(dataset, monkeypatch):
    conditions, out = dataset
    session, _ = syn.run_seg(monkeypatch, conditions, out, dict(syn.LEGACY_SEG_REQUEST))
    session.get_mask_path("drug", "img 01").unlink()
    syn.run_seg(monkeypatch, conditions, out,
                {**syn.LEGACY_SEG_REQUEST, "model_type": "cyto3", "skip_existing": True})
    first, second = _runs(out)
    assert first["kind"] == second["kind"] == "segmentation"
    assert first["images"]["ctrl/img 01"]["model"] == "Cellpose-SAM"
    assert second["images"]["drug/img 01"]["model"] == "Cellpose-SAM (was: Cyto3)"
    assert second["images"]["drug/img 01"]["used"] == "cpsam"
    for key in ("ctrl/img 01", "ctrl/img 02"):
        assert second["images"][key] == {"model": "existing mask — model not recorded by this run"}
    assert second["started_at"] <= second["finished_at"]
    assert second["nucleus_preview"]["label"] == "Cellpose-SAM (was: Nuclei)"


def test_a_quantification_run_without_mito_markers_records_no_nuclei_pass(dataset, monkeypatch):
    import cellquant.core.segmentation.cellpose_engine as ce

    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    conditions, out = dataset
    syn.run_quant(conditions, out, {**_request(), "mitochondrial_markers": ["Green"]})
    syn.run_quant(conditions, out, _request())
    with_mito, without = _runs(out)
    assert with_mito["nuclei_for_mito_correction"]["used"] == "cpsam"
    assert with_mito["mitochondrial_markers"] == ["Green"]
    assert without["nuclei_for_mito_correction"] is None
    assert without["kind"] == "quantification" and "at" in without


# ── Review: a quantification run records the QC settings it applied ──


def test_the_run_record_says_which_qc_filters_were_applied_and_what_they_removed(dataset):
    conditions, out = dataset
    syn.run_quant(conditions, out, _request(use_eccentricity=True, use_area_iqr=True, area_iqr_factor=1.5))
    (run,) = _runs(out)
    assert run["qc_filters"] == {
        "remove_border_objects": True, "min_area": None, "max_area": None,
        "area_iqr_factor": 1.5, "min_solidity": None, "max_eccentricity": 0.9,
        "min_circularity": None, "max_aspect_ratio": None,
    }
    assert run["qc_request"]["use_eccentricity"] is True and run["qc_request"]["use_solidity"] is False
    removed = run["qc_removed"]["ctrl/img 01"]
    assert (removed["border"], removed["eccentricity"], removed["area_large"], removed["total_kept"]) == (1, 1, 1, 7)
    assert run["settings"]["background_method"] == "auto"
    assert run["settings"]["marker_names"] == ["Green", "Red"]
    assert run["settings"]["outlier_threshold"] == 3.5


def test_qc_switched_off_is_recorded_as_off(dataset):
    conditions, out = dataset
    syn.run_quant(conditions, out, _request(enabled=False))
    (run,) = _runs(out)
    assert run["qc_filters"] is None and run["qc_removed"] == {}


# ── Review M7: GPU off is honoured by the nuclei pass and the GPU lock ──


@pytest.mark.parametrize("use_gpu", [False, True])
def test_the_nuclei_pass_uses_the_gpu_choice_sent(dataset, monkeypatch, use_gpu):
    import asyncio
    from types import SimpleNamespace

    import cellquant.core.segmentation.cellpose_engine as ce
    from cellquant.api.routers import quantification as router
    from cellquant.api.schemas.quantification import QuantificationRequest

    monkeypatch.setattr(ce, "CellposeEngine", syn.FakeEngine)
    syn.FakeEngine.created = []
    conditions, out = dataset
    session = syn.quant_session(conditions, out)
    submitted = {}
    monkeypatch.setattr(router, "get_session", lambda sid: session)
    monkeypatch.setattr(router, "get_task_queue",
                        lambda: SimpleNamespace(submit=lambda **kw: submitted.update(kw) or "t"))
    req = QuantificationRequest(session_id="s", marker_suffixes=syn.MARKER_SUFFIXES,
                                marker_names=syn.MARKER_NAMES, mitochondrial_markers=["Green"],
                                use_gpu=use_gpu)
    asyncio.run(router.start_quantification(req))
    assert submitted["gpu"] is use_gpu  # waits for the GPU lock only when it will use the GPU
    submitted["fn"](syn.new_task("quantification"), syn.fake_queue(), session, submitted["quant_params"])
    assert [e["use_gpu"] for e in syn.FakeEngine.created] == [use_gpu]


# ── Per-image "was quantified" record ──


def _only_edge_cell(masks):
    """ctrl/img 01 keeps only its edge-touching cell 8: border removal rejects every cell."""
    import numpy as np

    m = masks["ctrl"]["img 01"]
    masks["ctrl"]["img 01"] = np.where(m == 8, m, 0)
    return masks


def test_every_processed_image_is_listed_with_its_counts(dataset):
    conditions, out = dataset
    syn.run_quant(conditions, out, _request(), _only_edge_cell(syn.all_masks()))
    (run,) = _runs(out)
    assert run["images"] == {
        "ctrl/img 01": {"quantified": True, "n_segmented": 1, "n_after_qc": 0, "n_measured": 0},
        "ctrl/img 02": {"quantified": True, "n_segmented": 10, "n_after_qc": 10, "n_measured": 10},
        "drug/img 01": {"quantified": True, "n_segmented": 10, "n_after_qc": 9, "n_measured": 9},
    }


def test_was_quantified_tells_no_cell_passed_qc_from_never_quantified(dataset):
    from cellquant.tasks.run_record import was_quantified

    conditions, out = dataset
    assert was_quantified(out, "ctrl", "img 01") is None  # nothing run yet
    syn.run_quant(conditions, out, _request(), _only_edge_cell(syn.all_masks()))
    (run,) = _runs(out)
    rejected_all = was_quantified(out, "ctrl", "img 01")
    assert rejected_all == {"quantified": True, "n_measured": 0, "run_timestamp": run["at"]}
    assert was_quantified(out, "drug", "img 01")["n_measured"] == 9
    assert was_quantified(out, "ctrl", "img 99") is None  # never quantified
    # accepts a session too
    from types import SimpleNamespace
    assert was_quantified(SimpleNamespace(directory=out), "drug", "img 01")["quantified"]


def test_was_quantified_reads_the_latest_run_covering_the_image(dataset):
    from cellquant.tasks.run_record import was_quantified

    conditions, out = dataset
    syn.run_quant(conditions, out, _request(), _only_edge_cell(syn.all_masks()))
    syn.run_quant(conditions, out, _request(remove_border_objects=False), _only_edge_cell(syn.all_masks()))
    assert was_quantified(out, "ctrl", "img 01")["n_measured"] == 1
    # a later run that did not cover the image leaves its last answer standing
    only_drug = {"drug": syn.all_masks()["drug"]}
    syn.run_quant(conditions, out, _request(), only_drug)
    assert was_quantified(out, "ctrl", "img 01")["n_measured"] == 1


def test_an_image_without_its_marker_images_is_not_quantified(dataset):
    from cellquant.tasks.run_record import was_quantified

    conditions, out = dataset
    for chans in conditions["ctrl"]["image_sets"].values():
        chans.pop("w2"), chans.pop("w3")
    syn.run_quant(conditions, out, _request())
    assert was_quantified(out, "ctrl", "img 01") == {
        "quantified": False, "n_measured": 0, "run_timestamp": _runs(out)[-1]["at"]}


def test_jc1_removals_count_in_n_measured(tmp_path, monkeypatch):
    from cellquant.tasks.run_record import was_quantified

    conditions, masks = _jc1_experiment(tmp_path / "jc1 data")
    out = tmp_path / "jc1 data_output"
    body = {**syn.LEGACY_QUANT_PAGE_REQUEST, "marker_suffixes": ["red", "green"],
            "marker_names": ["Red", "Green"], "manual_background_value": 100.0,
            "jc1": {"red_marker": "Red", "green_marker": "Green", "min_area": 50, "require_positive": True}}
    syn.run_quant(conditions, out, body, masks)
    (run,) = _runs(out)
    assert run["images"]["jc1 cond/well A1"] == {
        "quantified": True, "n_segmented": 5, "n_after_qc": 5, "n_measured": 2}
    assert was_quantified(out, "jc1 cond", "well A1")["n_measured"] == 2


def test_outlier_flags_use_only_the_cells_jc1_keeps(tmp_path, monkeypatch):
    """The per-condition median/MAD behind the outlier flags must come from the cells that stay
    in the table, so JC-1 removes its cells first."""
    from cellquant.core.quantification import outliers

    seen = []
    real = outliers.flag_outliers_in_dataframe
    monkeypatch.setattr(outliers, "flag_outliers_in_dataframe",
                        lambda df, **kw: seen.append(sorted(df.CellID)) or real(df, **kw))
    conditions, masks = _jc1_experiment(tmp_path / "jc1 data")
    body = {**syn.LEGACY_QUANT_PAGE_REQUEST, "marker_suffixes": ["red", "green"],
            "marker_names": ["Red", "Green"], "manual_background_value": 100.0,
            "jc1": {"red_marker": "Red", "green_marker": "Green", "min_area": 50, "require_positive": True}}
    df = syn.run_quant(conditions, tmp_path / "out", body, masks)
    assert seen == [[1, 2]]
    assert sorted(df.CellID) == [1, 2] and any(c.startswith("is_outlier_") for c in df.columns)


@pytest.mark.parametrize("content", ["", "{", '{"runs": [{"kind": "quantif', "[]", '{"runs": 3}',
                                     '{"runs": [{"kind": "quantification", "images": {"a/b": 5}}]}'])
def test_was_quantified_never_raises_on_a_bad_file(tmp_path, content):
    from cellquant.tasks.run_record import RUN_RECORD_FILE, was_quantified

    path = tmp_path / "out put" / "results" / RUN_RECORD_FILE
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    assert was_quantified(tmp_path / "out put", "a", "b") is None


def test_appends_from_two_processes_are_all_kept(tmp_path):
    import json
    import subprocess
    import sys

    from cellquant.tasks.run_record import RUN_RECORD_FILE

    out = tmp_path / "shared out"
    script = (
        "import sys\n"
        "from cellquant.tasks.run_record import append_run\n"
        "for i in range(25):\n"
        "    append_run(sys.argv[1], {'kind': 'quantification', 'writer': sys.argv[2], 'i': i,"
        " 'images': {}})\n"
    )
    import os
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    procs = [subprocess.Popen([sys.executable, "-c", script, str(out), w], env=env) for w in ("A", "B")]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    runs = json.loads((out / "results" / RUN_RECORD_FILE).read_text(encoding="utf-8"))["runs"]
    assert sorted((r["writer"], r["i"]) for r in runs) == sorted((w, i) for w in "AB" for i in range(25))
    assert not list((out / "results").glob("*.tmp")) and not (out / "results" / (RUN_RECORD_FILE + ".lock")).exists()


def test_a_delete_pending_lock_is_waited_for_not_an_error(tmp_path, monkeypatch):
    """Windows refuses to create a file whose name is still "delete pending" (the previous writer has
    just removed the lock while a handle on it is open) with access denied: that is a held lock, so the
    writer waits instead of dropping its entry (it lost entries under load before)."""
    import json

    from cellquant.tasks import run_record

    real_open = run_record.os.open
    refusals = {"left": 3}

    def flaky_open(path, flags, *args):
        if str(path).endswith(".lock") and refusals["left"]:
            refusals["left"] -= 1
            raise PermissionError(13, "Access is denied", str(path))
        return real_open(path, flags, *args)

    monkeypatch.setattr(run_record.os, "open", flaky_open)
    run_record.append_run(tmp_path, {"kind": "quantification", "i": 1, "images": {}})
    assert refusals["left"] == 0
    runs = json.loads((tmp_path / "results" / run_record.RUN_RECORD_FILE).read_text(encoding="utf-8"))["runs"]
    assert [r["i"] for r in runs] == [1]


def test_a_record_held_open_for_a_moment_is_still_replaced(tmp_path, monkeypatch):
    """A reader (or a scanner) holding the record makes os.replace and the read fail for a moment; both
    are retried, so the entry is kept."""
    import json

    from cellquant.tasks import run_record

    run_record.append_run(tmp_path, {"kind": "quantification", "i": 1, "images": {}})
    real_replace = run_record.os.replace
    busy = {"replace": 5}

    def flaky_replace(src, dst):
        if busy["replace"]:
            busy["replace"] -= 1
            raise PermissionError(13, "The process cannot access the file", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(run_record.os, "replace", flaky_replace)
    run_record.append_run(tmp_path, {"kind": "quantification", "i": 2, "images": {}})
    runs = json.loads((tmp_path / "results" / run_record.RUN_RECORD_FILE).read_text(encoding="utf-8"))["runs"]
    assert [r["i"] for r in runs] == [1, 2]
    assert not list((tmp_path / "results").glob("*.tmp"))
