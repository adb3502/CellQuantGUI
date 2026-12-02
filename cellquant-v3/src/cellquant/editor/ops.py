"""Whole-image mask operations of the editor's Mask menu.

``apply_op`` is the one implementation. The legacy ``api/routers/masks.py``
endpoints (dilate, erode, smooth, fill-holes, clean-small) and the editor's
staged ``/op`` endpoint both call it. It is pure: a label array in, a new
label array out; nothing is read from or written to disk.

``dilate``, ``erode`` and ``smooth`` are the code that lived in ``masks.py``,
moved unchanged. ``fill_holes`` and ``clean_small`` without a selection are
also unchanged; with a selection they act on the selected cells only.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

Op = Literal["dilate", "erode", "smooth", "fill_holes", "clean_small"]
OPS = ("dilate", "erode", "smooth", "fill_holes", "clean_small")


def apply_op(
    masks: np.ndarray,
    op: Op,
    cell_ids: list[int],
    *,
    iterations: int = 1,
    sigma: float = 1.0,
    max_hole_size: Optional[int] = None,
    min_size: int = 50,
) -> np.ndarray:
    """Return ``masks`` with ``op`` applied to ``cell_ids`` (every cell when
    ``cell_ids`` is empty). ``masks`` is never modified."""
    if op == "dilate":
        return _dilate(masks, cell_ids, iterations)
    if op == "erode":
        return _erode(masks, cell_ids, iterations)
    if op == "smooth":
        return _smooth(masks, cell_ids, sigma)
    if op == "fill_holes":
        return _fill_holes(masks, cell_ids, max_hole_size)
    if op == "clean_small":
        return _clean_small(masks, cell_ids, min_size)
    raise ValueError(f"unknown mask operation: {op!r}")


def _dilate(masks, cell_ids, iterations):
    from cellquant.core.segmentation.mask_utils import dilate_masks

    if cell_ids:
        # Dilate only selected cells: extract subset, dilate, merge back
        subset = np.where(np.isin(masks, cell_ids), masks, 0)
        dilated_subset = dilate_masks(subset, iterations=iterations)
        new_masks = masks.copy()
        expanded = (dilated_subset > 0) & (masks == 0)
        new_masks[expanded] = dilated_subset[expanded]
        return new_masks
    return dilate_masks(masks, iterations=iterations)


def _erode(masks, cell_ids, iterations):
    from cellquant.core.segmentation.mask_utils import erode_masks

    if cell_ids:
        subset = np.where(np.isin(masks, cell_ids), masks, 0)
        eroded_subset = erode_masks(subset, iterations=iterations)
        new_masks = masks.copy()
        for cid in cell_ids:
            was_cell = masks == cid
            still_cell = eroded_subset == cid
            new_masks[was_cell & ~still_cell] = 0
        return new_masks
    return erode_masks(masks, iterations=iterations)


def _smooth(masks, cell_ids, sigma):
    from cellquant.core.segmentation.mask_utils import smooth_boundaries

    if cell_ids:
        selected = np.isin(masks, cell_ids)
        subset = np.where(selected, masks, 0)
        smoothed = smooth_boundaries(subset, sigma=sigma)
        # The other cells are invisible to the smoothing above: a selected cell
        # may only take background, never a pixel that belongs to another cell.
        smoothed[~(selected | (masks == 0))] = 0
        new_masks = masks.copy()
        new_masks[selected] = 0
        new_masks[smoothed > 0] = smoothed[smoothed > 0]
        return new_masks
    return smooth_boundaries(masks, sigma=sigma)


def _fill_holes(masks, cell_ids, max_hole_size):
    from cellquant.core.segmentation.mask_utils import fill_holes

    if not cell_ids:
        return fill_holes(masks, max_hole_size=max_hole_size)
    # Selected cells only, and only into background: no other pixel changes.
    subset = np.where(np.isin(masks, cell_ids), masks, 0)
    filled = fill_holes(subset, max_hole_size=max_hole_size)
    new_masks = masks.copy()
    gained = (filled > 0) & (masks == 0)
    new_masks[gained] = filled[gained]
    return new_masks


def _clean_small(masks, cell_ids, min_size):
    from cellquant.core.segmentation.mask_utils import clean_small_objects

    if not cell_ids:
        return clean_small_objects(masks, min_size=min_size)
    # Selected cells below min_size are removed; ids are not renumbered.
    ids = np.unique(masks)
    ids = ids[ids > 0]
    areas = np.bincount(masks.ravel(), minlength=int(ids.max()) + 1 if ids.size else 1)
    selected = {int(c) for c in cell_ids}
    doomed = [int(i) for i in ids if int(i) in selected and areas[i] < min_size]
    new_masks = masks.copy()
    if doomed:
        new_masks[np.isin(masks, doomed)] = 0
    return new_masks
