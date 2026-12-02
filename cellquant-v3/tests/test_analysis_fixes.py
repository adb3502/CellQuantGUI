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

