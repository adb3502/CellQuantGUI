"""Background away from every segmented object (plan 2026-12-04, Task 2).

``estimate_background(..., exclude=...)`` treats the objects in ``exclude``
(cells removed by edge removal or a QC filter) as objects: their pixels are
never background. The request field ``background_scope`` chooses the rule:
"all_objects" (what the app sends) or "kept_cells" (the old rule, and what a
request without the field means).
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from cellquant.core.quantification.background import estimate_background
from tests import analysis_synthetic as syn

METHODS = ["annular_ring", "masked_annular_ring", "voronoi", "rolling_ball",
           "white_tophat", "polynomial_surface", "global_roi"]
SMALL = dict(ball_radius=6)  # keeps the morphological methods fast on 96x96


@pytest.fixture
def two_touching_cells():
    """Cell 1 (kept, dim) with a bright cell 2 touching it (removed by QC),
    over a background with a gentle gradient and texture."""
    rr, cc = np.mgrid[0:96, 0:96]
    image = 100.0 + 0.3 * rr + ((rr * 31 + cc * 17) % 13)
    all_masks = np.zeros((96, 96), np.int32)
    all_masks[(rr - 40) ** 2 + (cc - 35) ** 2 <= 8 ** 2] = 1
    cell2 = ((rr - 40) ** 2 + (cc - 52) ** 2 <= 9 ** 2) & (all_masks == 0)
    all_masks[cell2] = 2
    image[all_masks == 1] += 300.0
    image[all_masks == 2] += 3000.0
    # halo of the bright cell: what made removed cells raise their neighbours' background
    halo = ((rr - 40) ** 2 + (cc - 52) ** 2 <= 13 ** 2) & (all_masks == 0)
    image[halo] += 400.0
    kept = np.where(all_masks == 1, 1, 0).astype(np.int32)
    return image.astype(np.uint16), all_masks, kept


def _bg_for(result, index=0):
    if result.per_cell_values is not None:
        return float(result.per_cell_values[index])
    return float(result.global_value)


def _same(a, b):
    assert a.method_used == b.method_used and a.method_reason == b.method_reason
    assert a.global_value == b.global_value and a.background_std == b.background_std
    assert a.low_confidence == b.low_confidence
    if a.per_cell_values is None:
        assert b.per_cell_values is None
    else:
        np.testing.assert_array_equal(a.per_cell_values, b.per_cell_values)


def test_removed_neighbour_does_not_change_background(two_touching_cells):
    """A kept cell's background is exactly what it was while its neighbour was kept."""
    image, all_masks, kept = two_touching_cells
    moved = []
    for method in METHODS:
        with_neighbour = estimate_background(image, all_masks, method, **SMALL)
        scoped = estimate_background(image, kept, method, exclude=all_masks, **SMALL)
        old_rule = estimate_background(image, kept, method, **SMALL)
        assert _bg_for(scoped) == _bg_for(with_neighbour), method
        assert scoped.background_std == with_neighbour.background_std, method
        if (_bg_for(old_rule), old_rule.background_std) != (_bg_for(scoped), scoped.background_std):
            moved.append(method)
    # under the old rule the removed bright cell leaked into these methods' background
    # (value or spread; the median-based voronoi and global values are robust to it here)
    assert {"annular_ring", "masked_annular_ring", "voronoi", "polynomial_surface", "global_roi"} <= set(moved)


def test_background_pixels_are_in_no_object(two_touching_cells):
    image, all_masks, kept = two_touching_cells
    free = image[all_masks == 0].astype(np.float64)
    res = estimate_background(image, kept, "global_roi", exclude=all_masks)
    assert res.global_value == float(np.median(free))
    assert res.background_std == float(np.std(free))
    # a boolean exclusion array means the same objects
    res_bool = estimate_background(image, kept, "global_roi", exclude=all_masks > 0)
    assert res_bool.global_value == res.global_value


def test_exclude_none_is_unchanged(two_touching_cells):
    image, all_masks, kept = two_touching_cells
    for method in METHODS + ["auto"]:
        _same(estimate_background(image, kept, method, **SMALL),
              estimate_background(image, kept, method, exclude=None, **SMALL))
        # nothing removed: excluding the kept cells themselves changes nothing
        _same(estimate_background(image, all_masks, method, **SMALL),
              estimate_background(image, all_masks, method, exclude=all_masks, **SMALL))


def test_labels_that_clash_with_kept_cells_are_still_excluded(two_touching_cells):
    """An exclusion array numbered independently of the kept cells (its cell 2 is
    called 1 there) still keeps those pixels out of the background."""
    image, all_masks, kept = two_touching_cells
    other_numbering = np.where(all_masks == 2, 1, 0).astype(np.int32)
    for method in METHODS:
        a = estimate_background(image, kept, method, exclude=all_masks, **SMALL)
        b = estimate_background(image, kept, method, exclude=other_numbering, **SMALL)
        assert a.background_std == b.background_std, method
        if method in ("voronoi", "rolling_ball", "white_tophat", "polynomial_surface", "global_roi"):
            # these do not depend on which object a pixel is nearest to by number
            assert _bg_for(a) == _bg_for(b), method


def test_exclude_of_another_shape_is_refused(two_touching_cells):
    image, _, kept = two_touching_cells
    with pytest.raises(ValueError, match="shape"):
        estimate_background(image, kept, "voronoi", exclude=np.zeros((10, 10), np.int32))


def test_auto_method_does_not_switch_when_a_cell_is_removed():
    """Coverage is counted over every object, so removing cells cannot move
    the automatic choice from the crowded-field method to another one."""
    rr, cc = np.mgrid[0:60, 0:60]
    image = (200.0 + ((rr * 7 + cc * 3) % 11)).astype(np.uint16)
    all_masks = np.zeros((60, 60), np.int32)
    label = 0
    for r0 in range(0, 60, 10):
        for c0 in range(0, 60, 10):
            label += 1
            all_masks[r0:r0 + 9, c0:c0 + 9] = label   # 81 % coverage
    kept = np.where(all_masks <= 6, all_masks, 0)      # one row of cells kept
    with_all = estimate_background(image, all_masks, "auto")
    scoped = estimate_background(image, kept, "auto", exclude=all_masks)
    old_rule = estimate_background(image, kept, "auto")
    assert with_all.method_used == "masked_annular_ring"
    assert scoped.method_used == "masked_annular_ring"
    assert old_rule.method_used != "masked_annular_ring"
    np.testing.assert_array_equal(scoped.per_cell_values, with_all.per_cell_values[:6])


def test_ring_with_no_usable_pixels_falls_back_as_before():
    """A kept cell enclosed by a removed one has no ring pixels left: it gets the
    median of the object-free pixels, the fallback a crowded cell always had."""
    rr, cc = np.mgrid[0:80, 0:80]
    image = (100.0 + ((rr * 5 + cc * 11) % 9)).astype(np.float64)
    all_masks = np.zeros((80, 80), np.int32)
    all_masks[(rr - 40) ** 2 + (cc - 40) ** 2 <= 20 ** 2] = 2   # removed, encloses cell 1
    all_masks[(rr - 40) ** 2 + (cc - 40) ** 2 <= 6 ** 2] = 1
    image[all_masks == 2] += 5000.0
    kept = np.where(all_masks == 1, 1, 0).astype(np.int32)
    res = estimate_background(image, kept, "annular_ring", exclude=all_masks)
    assert res.per_cell_values[0] == float(np.median(image[all_masks == 0]))
    old_rule = estimate_background(image, kept, "annular_ring")
    assert old_rule.per_cell_values[0] > 5000.0   # the old rule sampled the removed cell


# ── through the worker (synthetic experiment) ──


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "my data"
    return syn.write_dataset(root), tmp_path / "my data_output"


def _request(**over):
    body = copy.deepcopy(syn.LEGACY_QUANT_PAGE_REQUEST)
    body.update(over)
    return body


def _last_run(out):
    runs = json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]
    return [r for r in runs if r.get("kind") == "quantification"][-1]


def test_worker_old_request_is_bit_identical_and_records_kept_cells(dataset):
    from tests.test_analysis_regression import REFERENCE

    conditions, out = dataset
    df = syn.run_quant(conditions, out, _request())
    assert_frame_equal(df.reset_index(drop=True), pd.read_parquet(REFERENCE / "quant_default.parquet"),
                       check_exact=True)
    run = _last_run(out)
    assert run["background_scope"] == "kept_cells"
    assert "background_scope" not in run["params"]   # the request's own settings, unchanged
    # saying "kept_cells" explicitly is the same rule
    df2 = syn.run_quant(conditions, out, _request(background_scope="kept_cells"))
    assert_frame_equal(df2.reset_index(drop=True), df.reset_index(drop=True), check_exact=True)


def test_worker_all_objects_records_scope_and_differs_where_expected(dataset):
    """Cell 8 touches the border and is removed: only its neighbours' background
    moves; every pixel sum, area and flag stays as it was."""
    conditions, out = dataset
    old = syn.run_quant(conditions, out, _request()).reset_index(drop=True)
    new = syn.run_quant(conditions, out, _request(background_scope="all_objects")).reset_index(drop=True)
    assert _last_run(out)["background_scope"] == "all_objects"
    assert list(new.columns) == list(old.columns)
    for col in ("CellID", "Area", "Green_IntegratedDensity", "Red_IntegratedDensity", "is_border"):
        if col in old.columns:
            assert_frame_equal(new[[col]], old[[col]], check_exact=True)
    changed = new["Green_Background"].to_numpy() != old["Green_Background"].to_numpy()
    assert changed.any()
    assert not changed.all()


def test_worker_all_objects_equals_old_rule_when_nothing_is_removed(dataset):
    """With edge removal and every filter off no cell is removed, so the two
    rules are the same pixels and the same numbers."""
    conditions, out = dataset
    off = {"enabled": False}
    old = syn.run_quant(conditions, out, _request(qc_filters=off))
    new = syn.run_quant(conditions, out, _request(qc_filters=off, background_scope="all_objects"))
    assert_frame_equal(new.reset_index(drop=True), old.reset_index(drop=True), check_exact=True)


def test_lab_note_example_a_filter_no_longer_moves_the_kept_cells(dataset):
    """The numbers in docs/analysis-changes-2026-12.md section 12 (ctrl / img 01, green):
    ticking the Area Filter removes the 709-pixel cell 7. Under the old rule its neighbour,
    cell 2, then got background 170.75 and CTCF 41,790 and Auto switched method; under
    "all_objects" cell 2 keeps exactly the values it has with the filter off."""
    conditions, out = dataset
    area_on = {**syn.LEGACY_QUANT_PAGE_REQUEST["qc_filters"], "area_iqr_factor": 1.5, "use_area_iqr": True}

    def cell2(**over):
        df = syn.run_quant(conditions, out, _request(**over))
        img = df[(df.Condition == "ctrl") & (df.ImageSet == "img 01")]
        return img, img[img.CellID == 2].iloc[0]

    img_old, old_off = cell2()
    _, old_on = cell2(qc_filters=area_on)
    img_new, new_off = cell2(background_scope="all_objects")
    img_new_on, new_on = cell2(qc_filters=area_on, background_scope="all_objects")
    assert (old_off.Green_Background, round(old_off.Green_CTCF)) == (107.0, 57920)
    assert (round(old_on.Green_Background, 2), round(old_on.Green_CTCF)) == (170.75, 41790)
    assert old_on.background_method == "polynomial_surface"
    assert (new_off.Green_Background, round(new_off.Green_CTCF)) == (106.0, 58173)
    for col in ("Green_Background", "Green_CTCF", "Red_Background", "Red_CTCF", "background_method"):
        assert new_on[col] == new_off[col], col
    assert len(img_new_on) == 8 and len(img_new) == len(img_old) == 9
    assert round(img_old.Green_CTCF.mean()) == 80903 and round(img_new.Green_CTCF.mean()) == 80931
    assert round(img_new_on.Green_CTCF.mean()) == 52938


def test_worker_refuses_an_unknown_scope(dataset):
    from cellquant.tasks.worker import run_quantification_task

    conditions, out = dataset
    session = syn.quant_session(conditions, out)
    with pytest.raises(ValueError, match="background_scope"):
        run_quantification_task(syn.new_task("quantification"), syn.fake_queue(), session,
                                _request(background_scope="everything"))

# The route, run record and partial update are in tests/editor/test_background_scope_app.py.
