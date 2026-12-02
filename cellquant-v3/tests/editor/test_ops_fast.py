"""The bounding-box-local dilate, erode and fill holes of editor.ops give exactly
what mask_utils' whole-image versions give (those cost cells x image pixels)."""
import time

import numpy as np
import pytest

from cellquant.core.segmentation import mask_utils
from cellquant.editor import ops

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*binary_(dilation|erosion).*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:Parameter `min_size` is deprecated:FutureWarning"),
]


def random_mask(seed: int, shape=(70, 90), cells=14, dtype=np.int32, sparse=False) -> np.ndarray:
    """Overlapping blobs painted in random order (so cells touch, nest and hug the image border), holes
    punched in some, ids not consecutive."""
    rng = np.random.default_rng(seed)
    m = np.zeros(shape, dtype)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    ids = rng.choice(np.arange(1, 3 * cells), cells, replace=False)
    if sparse:
        ids = ids * 7_000_001  # beyond what find_objects is given directly
    for cid in ids:
        cy, cx = rng.integers(-5, shape[0] + 5), rng.integers(-5, shape[1] + 5)
        ry, rx = rng.integers(2, 16), rng.integers(2, 16)
        blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        m[blob] = cid
        if rng.random() < 0.5 and ry > 4 and rx > 4:  # a hole, sometimes holding another cell
            hole = ((yy - cy) / (ry / 3)) ** 2 + ((xx - cx) / (rx / 3)) ** 2 <= 1
            m[hole & blob] = 0
            if rng.random() < 0.4:
                m[hole & blob & (yy == cy)] = int(ids[rng.integers(0, len(ids))])
    return m


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("iterations", [1, 2, 3])
def test_dilate_matches_the_legacy_function(seed, iterations):
    m = random_mask(seed)
    assert np.array_equal(ops._fast_dilate_masks(m, iterations), mask_utils.dilate_masks(m, iterations))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("iterations", [1, 2, 3])
def test_erode_matches_the_legacy_function(seed, iterations):
    m = random_mask(seed)
    assert np.array_equal(ops._fast_erode_masks(m, iterations), mask_utils.erode_masks(m, iterations))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("max_hole", [None, 0, 6, 40])
def test_fill_holes_matches_the_legacy_function(seed, max_hole):
    m = random_mask(seed)
    assert np.array_equal(ops._fast_fill_holes(m, max_hole), mask_utils.fill_holes(m, max_hole))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32, np.uint32, np.int64])
def test_every_label_dtype_matches_and_keeps_its_dtype(dtype):
    m = random_mask(3, cells=9, dtype=dtype)
    for fast, legacy, arg in (
        (ops._fast_dilate_masks, mask_utils.dilate_masks, 2),
        (ops._fast_erode_masks, mask_utils.erode_masks, 2),
        (ops._fast_fill_holes, mask_utils.fill_holes, None),
    ):
        out = fast(m, arg)
        assert out.dtype == dtype and np.array_equal(out, legacy(m, arg))


def test_sparse_huge_ids_match_without_a_list_as_long_as_the_largest_id():
    m = random_mask(5, cells=10, dtype=np.int64, sparse=True)
    assert m.max() > mask_utils.DENSE_LABELS_ABOVE
    assert np.array_equal(ops._fast_dilate_masks(m, 2), mask_utils.dilate_masks(m, 2))
    assert np.array_equal(ops._fast_erode_masks(m, 1), mask_utils.erode_masks(m, 1))
    assert np.array_equal(ops._fast_fill_holes(m), mask_utils.fill_holes(m))


def test_no_cells_and_zero_iterations():
    empty = np.zeros((20, 30), np.int32)
    for fast in (ops._fast_dilate_masks, ops._fast_erode_masks):
        assert np.array_equal(fast(empty, 3), empty)
    m = random_mask(1)
    assert np.array_equal(ops._fast_dilate_masks(m, 0), mask_utils.dilate_masks(m, 0))
    assert np.array_equal(ops._fast_erode_masks(m, 0), mask_utils.erode_masks(m, 0))


def test_a_one_pixel_image_and_a_cell_filling_the_image():
    for shape in ((1, 1), (1, 7), (6, 1), (5, 5)):
        m = np.ones(shape, np.int32)
        for fast, legacy in ((ops._fast_dilate_masks, mask_utils.dilate_masks), (ops._fast_erode_masks, mask_utils.erode_masks)):
            assert np.array_equal(fast(m, 2), legacy(m, 2)), shape
        assert np.array_equal(ops._fast_fill_holes(m), mask_utils.fill_holes(m))


def test_negative_labels_fall_back_to_the_legacy_functions():
    m = random_mask(2)
    m[3:6, 3:6] = -4
    assert np.array_equal(ops._fast_dilate_masks(m, 1), mask_utils.dilate_masks(m, 1))
    assert np.array_equal(ops._fast_erode_masks(m, 1), mask_utils.erode_masks(m, 1))
    assert np.array_equal(ops._fast_fill_holes(m), mask_utils.fill_holes(m))


@pytest.mark.parametrize("seed", range(6))
def test_selection_variants_match_the_legacy_composition(seed):
    """apply_op with a selection is what the whole-image functions give, merged as before."""
    m = random_mask(seed)
    ids = [int(i) for i in np.unique(m)[1::2]]
    subset = np.where(np.isin(m, ids), m, 0)
    want = m.copy()
    grown = mask_utils.dilate_masks(subset, 2)
    gained = (grown > 0) & (m == 0)
    want[gained] = grown[gained]
    assert np.array_equal(ops.apply_op(m, "dilate", ids, iterations=2), want)

    eroded = mask_utils.erode_masks(subset, 2)
    want = m.copy()
    for cid in ids:
        want[(m == cid) & (eroded != cid)] = 0
    assert np.array_equal(ops.apply_op(m, "erode", ids, iterations=2), want)


def test_cost_follows_the_cells_not_cells_times_image():
    """2048 x 2048 with 100 cells: the whole-image versions take about 8 s, 4 s and 21 s here; the
    windowed ones a fraction of a second. A generous bound, so a slow machine does not flake."""
    m = np.zeros((2048, 2048), np.int32)
    yy, xx = np.mgrid[:200, :200]
    disc = (yy - 100) ** 2 + (xx - 100) ** 2 <= 80 * 80
    cid = 1
    for y in range(0, 2000, 200):
        for x in range(0, 2000, 200):
            m[y:y + 200, x:x + 200][disc] = cid
            cid += 1
    started = time.perf_counter()
    ops._fast_dilate_masks(m, 2)
    ops._fast_erode_masks(m, 2)
    ops._fast_fill_holes(m)
    assert time.perf_counter() - started < 6.0
