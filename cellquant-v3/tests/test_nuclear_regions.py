"""Nuclear-region statistics per cell, and the cytoplasmic MCF of
mitochondria-corrected cells (plan 2026-12-04, Task 3).

Hand-computed cell used below: a 20x20 cell (A = 400) on a flat background
of 100, a 10x10 nucleus inside it (A_n = 100) at 500, the rest of the cell
(cytoplasm, 300 pixels) at 300.

    corrected CTCF = 300*300 - 300*100        = 60,000
    CytoArea       = 400 - 100                = 300
    MCF_Cyto       = 60,000 / 300             = 200
    old MCF        = 60,000 / 400             = 150   (whole-cell area)
"""
import tracemalloc

import numpy as np
import pytest

from cellquant.core.quantification.ctcf import (
    calculate_ctcf_vectorized,
    nuclear_region_stats,
    results_to_dataframe,
)


def _loop_oracle(marker_image, cell_masks, nuclear_masks, cell_labels):
    """The per-cell loop that ``nuclear_region_stats`` replaces (kept as the oracle)."""
    signals = np.zeros(len(cell_labels), dtype=np.float64)
    areas = np.zeros(len(cell_labels), dtype=np.float64)
    for i, cell_id in enumerate(cell_labels):
        inside = (cell_masks == cell_id) & (nuclear_masks > 0)
        if np.any(inside):
            signals[i] = marker_image[inside].sum()
            areas[i] = float(np.count_nonzero(inside))
    return signals, areas


def _hand_cell():
    img = np.full((40, 40), 100.0)
    cells = np.zeros((40, 40), dtype=np.int32)
    nuc = np.zeros((40, 40), dtype=np.int32)
    cells[10:30, 10:30] = 1
    img[10:30, 10:30] = 300.0
    nuc[15:25, 15:25] = 1
    img[15:25, 15:25] = 500.0
    return img.astype(np.uint16), cells, nuc


@pytest.fixture
def rng():
    return np.random.default_rng(20261204)


def test_stats_match_the_per_cell_loop_on_random_masks(rng):
    for _ in range(5):
        shape = (64, 80)
        cells = rng.integers(0, 12, size=shape).astype(np.int32)
        cells[rng.random(shape) < 0.3] = 0
        nuc = (rng.random(shape) < 0.4).astype(np.int32) * rng.integers(1, 5, size=shape).astype(np.int32)
        img = rng.integers(0, 4000, size=shape).astype(np.float64)
        labels = np.unique(cells)
        labels = labels[labels != 0]
        got_i, got_a = nuclear_region_stats(img, cells, nuc, labels)
        exp_i, exp_a = _loop_oracle(img, cells, nuc, labels)
        assert got_i.dtype == np.float64 and got_a.dtype == np.float64
        np.testing.assert_array_equal(got_a, exp_a)
        np.testing.assert_array_equal(got_i, exp_i)  # integer-valued pixels: sums are exact in any order
        # float pixels (after flat-field correction): equal to summation-order rounding
        fimg = img * 1.37 + 0.11
        np.testing.assert_allclose(nuclear_region_stats(fimg, cells, nuc, labels)[0],
                                   _loop_oracle(fimg, cells, nuc, labels)[0], rtol=1e-12, atol=0)


def test_two_nuclei_in_one_cell_are_summed():
    img = np.zeros((20, 20)) + 1.0
    cells = np.zeros((20, 20), dtype=np.int32)
    cells[2:18, 2:18] = 7
    nuc = np.zeros((20, 20), dtype=np.int32)
    nuc[4:6, 4:6] = 1      # 4 pixels
    nuc[10:13, 10:13] = 2  # 9 pixels
    img[4:6, 4:6] = 10.0
    img[10:13, 10:13] = 20.0
    i, a = nuclear_region_stats(img, cells, nuc, np.array([7]))
    assert a.tolist() == [13.0] and i.tolist() == [4 * 10.0 + 9 * 20.0]


def test_nucleus_spanning_two_cells_is_split_by_cell():
    img = np.arange(100, dtype=np.float64).reshape(10, 10)
    cells = np.zeros((10, 10), dtype=np.int32)
    cells[:, :5] = 1
    cells[:, 5:] = 2
    nuc = np.zeros((10, 10), dtype=np.int32)
    nuc[3:6, 3:8] = 1  # 3 rows x columns 3..7: 2 columns in cell 1, 3 in cell 2
    i, a = nuclear_region_stats(img, cells, nuc, np.array([1, 2]))
    assert a.tolist() == [6.0, 9.0]
    assert i[0] == img[3:6, 3:5].sum() and i[1] == img[3:6, 5:8].sum()


def test_nuclear_pixels_outside_every_cell_are_ignored():
    img = np.full((10, 10), 5.0)
    cells = np.zeros((10, 10), dtype=np.int32)
    cells[0:4, 0:4] = 3
    nuc = np.zeros((10, 10), dtype=np.int32)
    nuc[2:8, 2:8] = 1  # 4 pixels inside cell 3, the rest in no cell
    i, a = nuclear_region_stats(img, cells, nuc, np.array([3]))
    assert a.tolist() == [4.0] and i.tolist() == [20.0]


def test_a_label_without_nuclear_pixels_gets_zero_and_order_follows_cell_labels():
    img = np.ones((6, 6))
    cells = np.zeros((6, 6), dtype=np.int32)
    cells[0:3, 0:3] = 9
    cells[3:6, 3:6] = 4
    nuc = np.zeros((6, 6), dtype=np.int32)
    nuc[4, 4] = 1
    i, a = nuclear_region_stats(img, cells, nuc, np.array([9, 4]))
    assert a.tolist() == [0.0, 1.0] and i.tolist() == [0.0, 1.0]


def test_sparse_huge_labels_use_little_memory():
    shape = (256, 256)
    img = np.full(shape, 3.0)
    cells = np.zeros(shape, dtype=np.int64)
    cells[10:50, 10:50] = 1
    cells[100:140, 100:140] = 2_000_000_000
    nuc = np.zeros(shape, dtype=np.int64)
    nuc[20:30, 20:30] = 2_000_000_000
    nuc[110:120, 110:120] = 5
    tracemalloc.start()
    try:
        i, a = nuclear_region_stats(img, cells, nuc, np.array([1, 2_000_000_000]))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert a.tolist() == [100.0, 100.0] and i.tolist() == [300.0, 300.0]
    assert peak_bytes < 16 * 2**20


def test_the_old_name_is_an_alias():
    from cellquant.core.quantification import ctcf

    assert ctcf._calculate_nuclear_signal is ctcf.nuclear_region_stats


# ── cytoplasmic MCF ──────────────────────────────────────────────


def test_mcf_cyto_is_corrected_ctcf_over_cytoplasm_area():
    img, cells, nuc = _hand_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
    assert r.ctcf[0] == 60000.0
    assert r.cyto_area[0] == 300
    assert r.mcf_cyto[0] == pytest.approx(200.0)


def test_mcf_cyto_uses_each_cells_own_background():
    img, cells, nuc = _hand_cell()
    r = calculate_ctcf_vectorized(img, cells, 0.0, "TMRM", per_cell_backgrounds=np.array([100.0]),
                                  nuclear_masks=nuc, is_mitochondrial=True)
    assert r.mcf_cyto[0] == pytest.approx(200.0) and r.cyto_area[0] == 300


def test_uncorrected_cell_has_empty_mcf_cyto():
    img, cells, _ = _hand_cell()
    for nuc in (np.zeros_like(cells), None):
        r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
        assert r.mito_corrected.tolist() == [False]
        assert np.isnan(r.mcf_cyto[0]) and np.isnan(r.cyto_area[0])


def test_nucleus_covering_whole_cell_has_empty_mcf_cyto():
    img, cells, _ = _hand_cell()
    nuc = cells.copy()
    with np.errstate(all="raise"):  # no division warning either
        r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
    assert r.mito_corrected.tolist() == [True]
    assert np.isnan(r.mcf_cyto[0]) and np.isnan(r.cyto_area[0])


def test_ordinary_marker_has_no_cytoplasmic_fields():
    img, cells, nuc = _hand_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "GFP", nuclear_masks=nuc, is_mitochondrial=False)
    assert r.mcf_cyto is None and r.cyto_area is None


def _frame(**markers):
    return results_to_dataframe(markers, condition="c", image_set="i")


def test_dataframe_has_mcf_cyto_and_no_mcf_for_mito_marker():
    img, cells, nuc = _hand_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
    df = _frame(TMRM=r)
    assert "TMRM_MCF" not in df.columns
    assert df["TMRM_MCF_Cyto"].tolist() == [200.0]
    assert df["TMRM_CytoArea"].tolist() == [300.0]
    assert df["TMRM_CTCF"].tolist() == [60000.0] and df["mito_corrected"].tolist() == [True]


def test_dataframe_keeps_mcf_for_ordinary_marker():
    img, cells, nuc = _hand_cell()
    mito = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
    plain = calculate_ctcf_vectorized(img, cells, 100.0, "GFP", nuclear_masks=nuc, is_mitochondrial=False)
    df = _frame(GFP=plain, TMRM=mito)
    assert df["GFP_MCF"].tolist() == [plain.ctcf[0] / 400]
    assert "GFP_MCF_Cyto" not in df.columns and "GFP_CytoArea" not in df.columns
    assert "TMRM_MCF" not in df.columns and "TMRM_MCF_Cyto" in df.columns


def test_uncorrected_rows_are_empty_not_zero_in_the_table():
    img, cells, _ = _hand_cell()
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=np.zeros_like(cells),
                                  is_mitochondrial=True)
    df = _frame(TMRM=r)
    assert df["TMRM_MCF_Cyto"].isna().all() and df["TMRM_CytoArea"].isna().all()
