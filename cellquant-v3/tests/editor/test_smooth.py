"""mask_utils.smooth_boundaries: close, then open, each cell on its own.

Smoothing never grows a cell into a neighbour, never changes an id, and
never makes a cell disappear. Its strength is whole pixels, ``max(1, int(sigma))``.
"""
import numpy as np
import pytest

from cellquant.core.segmentation.mask_utils import smooth_boundaries
from cellquant.editor.ops import apply_op

pytestmark = pytest.mark.filterwarnings("ignore:.*binary_(dilation|erosion).*:FutureWarning")


def _blob(spur=True, pit=True):
    m = np.zeros((50, 60), np.int32)
    m[10:30, 10:40] = 1
    if spur:
        m[8:10, 24:26] = 1      # a 2x2 protrusion (thinner than the strength-2 opening)
    if pit:
        m[18:20, 10:12] = 0     # a 2x2 notch in the left edge
    return m


def test_shape_dtype_and_input_are_preserved():
    m = _blob().astype(np.uint16)
    before = m.copy()
    out = smooth_boundaries(m, sigma=1.0)
    assert out.shape == m.shape and out.dtype == m.dtype
    assert np.array_equal(m, before), "the input is not modified"


def test_small_protrusion_is_removed_and_notch_filled():
    m = _blob()
    out = smooth_boundaries(m, sigma=2.0)
    assert (out[8:10, 24:26] == 0).all(), "the spur is shaved off"
    assert (out[18:20, 11] == 1).all(), "the notch is no deeper than a pixel"
    assert (out[10:30, 10:40] == 1).sum() >= 590, "the body stays"


def test_a_round_blob_barely_changes_and_smoothing_is_idempotent_on_isolated_cells():
    from skimage.morphology import disk
    m = np.zeros((60, 80), np.int32)
    m[5:30, 5:30][disk(12)[:25, :25] > 0] = 3
    once = smooth_boundaries(m, sigma=2.0)
    assert (once != m).sum() <= 4, "only the one-pixel tips of the digital disk go"
    assert np.array_equal(smooth_boundaries(once, sigma=2.0), once)
    ragged = _blob()
    first = smooth_boundaries(ragged, sigma=2.0)
    assert not np.array_equal(first, ragged)
    assert np.array_equal(smooth_boundaries(first, sigma=2.0), first)


def test_no_cell_grows_into_a_neighbour_or_changes_id():
    m = np.zeros((40, 60), np.int32)
    m[5:35, 5:25] = 1
    m[5:35, 26:45] = 2          # a 1-px gap between them
    m[18:22, 25] = 0            # already background
    m[10:12, 25] = 1            # cell 1 reaches across the gap
    out = smooth_boundaries(m, sigma=2.0)
    own = m > 0
    # A pixel that belonged to a cell is that cell's or background, never another's.
    assert ((out[own] == m[own]) | (out[own] == 0)).all()
    assert set(np.unique(out)) <= {0, 1, 2}
    assert (out == 1).any() and (out == 2).any()


def test_a_cell_smaller_than_the_strength_is_kept():
    m = np.zeros((20, 20), np.int32)
    m[5:7, 5:7] = 4
    out = smooth_boundaries(m, sigma=3.0)
    assert np.array_equal(out, m)


def test_cells_on_the_image_border_are_not_eroded_by_the_border():
    m = np.zeros((30, 40), np.int32)
    m[10:20, :] = 1             # a band that runs off both sides of the image
    out = smooth_boundaries(m, sigma=2.0)
    assert np.array_equal(out, m)


def test_sigma_is_whole_pixels_and_at_least_one():
    m = _blob()
    assert np.array_equal(smooth_boundaries(m, sigma=0.2), smooth_boundaries(m, sigma=1.0))
    assert np.array_equal(smooth_boundaries(m, sigma=2.9), smooth_boundaries(m, sigma=2.0))


def test_empty_mask_is_returned_empty():
    m = np.zeros((10, 10), np.int32)
    assert np.array_equal(smooth_boundaries(m), m)


def test_apply_op_smooth_with_selection_leaves_other_cells_alone():
    m = np.zeros((50, 90), np.int32)
    m[10:30, 10:40] = 1
    m[8:10, 24:26] = 1          # spur on cell 1
    m[10:30, 41:70] = 2         # touching-ish neighbour, 1 px gap
    m[8:10, 55:57] = 2          # spur on cell 2
    out = apply_op(m, "smooth", [1], sigma=2.0)
    assert (out[8:10, 24:26] == 0).all()
    assert (out[8:10, 55:57] == 2).all(), "unselected cell 2 keeps its spur"
    assert np.array_equal(out[:, 41:], m[:, 41:])


def test_smoothing_with_a_selection_never_takes_an_unselected_cells_pixels():
    m = np.zeros((40, 60), np.int32)
    m[5:35, 5:25] = 1
    m[5:35, 27:50] = 2
    m[18:22, 25:27] = 0         # gap, then a notch in cell 2's edge, filled by closing
    m[19:21, 27:29] = 0
    out = apply_op(m, "smooth", [1], sigma=2.0)
    assert np.array_equal(out[m == 2], m[m == 2]), "cell 2 is exactly as it was"
    assert (out[m == 0] == 2).sum() == 0, "and has not grown"


@pytest.mark.parametrize("seed", range(6))
def test_random_cells_keep_ids_and_never_take_each_others_pixels(seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((90, 120), np.int32)
    for cell_id in range(1, 14):
        y, x = rng.integers(0, 80), rng.integers(0, 105)
        h, w = rng.integers(3, 25), rng.integers(3, 30)
        free = m[y:y + h, x:x + w] == 0
        m[y:y + h, x:x + w][free] = cell_id
    out = smooth_boundaries(m, sigma=float(rng.integers(1, 4)))
    own = m > 0
    assert ((out[own] == m[own]) | (out[own] == 0)).all()
    assert set(np.unique(out)) == set(np.unique(m)), "every cell survives, none appears"


def test_smoothing_a_selected_cell_does_not_overwrite_a_cell_in_its_bay():
    m = np.zeros((40, 60), np.int32)
    m[5:35, 5:25] = 1
    m[18:21, 15:25] = 2         # a thin cell lying in a bay of cell 1 (open to the right)
    out = apply_op(m, "smooth", [1], sigma=2.0)
    assert np.array_equal(out[m == 2], m[m == 2])
    assert np.array_equal(apply_op(m, "smooth", [2], sigma=1.0)[m == 1], m[m == 1])
