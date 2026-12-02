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

import logging
import os
import re
import stat
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import HTTPException

from cellquant import paths
from cellquant.api.schemas.editor import MaskFingerprint
from cellquant.editor import commit

logger = logging.getLogger(__name__)

Op = Literal["dilate", "erode", "smooth", "fill_holes", "clean_small"]

STAGED_NAME = re.compile(r"^[0-9a-f]{32}\.npy$")
# A staged result nobody collected (the app was closed or the request timed out) goes after this long.
STALE_STAGED_SECONDS = 3600
# What the editor reads (see desktop/src-tauri/src/editor/npy.rs).
EDITOR_DTYPES = {np.dtype(t) for t in ("u1", "u2", "i2", "i4", "u4", "i8", "u8")}
NO_MASK = "This image has no mask yet"
NOT_LABELS = "The mask is not a 2-D integer label image"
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


def _sweep_staged(folder: Path) -> None:
    """Delete staged results (``<32 hex>.npy``) older than an hour. Best effort;
    only plain files with that exact name, so nothing else in the folder is touched."""
    cutoff = time.time() - STALE_STAGED_SECONDS
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        try:
            st = entry.stat(follow_symlinks=False)
            if STAGED_NAME.match(entry.name) and stat.S_ISREG(st.st_mode) and st.st_mtime < cutoff:
                os.unlink(entry.path)
        except OSError:
            logger.debug("could not remove stale staged file %s", entry.path)


def _editor_dtype(out: np.ndarray, like: np.dtype) -> np.ndarray:
    """``out`` in the mask's own dtype when that holds it, else one the editor can read."""
    if out.dtype in EDITOR_DTYPES:
        return out
    top = int(out.max()) if out.size else 0
    for dtype in (like, np.dtype("i4"), np.dtype("i8")):
        if dtype in EDITOR_DTYPES and top <= np.iinfo(dtype).max:
            return out.astype(dtype)
    raise HTTPException(500, "The result has labels too large to store")


def stage_op(session, condition: str, base_name: str, kind: str, op: Op, cell_ids: list[int],
             fingerprint: MaskFingerprint, **params) -> Path:
    """Run ``op`` on the committed mask and write the whole result to a new
    ``<uuid>.npy`` in the per-user staged folder; return its path.

    The mask file is read, never written, and nothing in the session changes:
    the editor diffs the staged file into its own labels. The mask must be
    exactly the file ``fingerprint`` names (``commit.Conflict`` otherwise); the
    commit lock is held only while it is read, so a save is never held up by
    the computation.
    """
    if kind == "tracked":
        raise HTTPException(400, commit.TRACKED_VIEW_ONLY)
    target = commit.target_path(session, condition, base_name, kind)
    with commit._target_lock(target):
        current = commit.fingerprint(target)
        if current is None:
            raise HTTPException(404, NO_MASK)
        if current != fingerprint:
            raise commit.Conflict(current)
        masks = np.load(target, allow_pickle=False)
        if commit.fingerprint(target) != current:
            raise commit.Conflict(commit.fingerprint(target))
    if masks.ndim != 2 or masks.dtype.kind not in "iu":
        raise HTTPException(422, NOT_LABELS)
    out = _editor_dtype(np.ascontiguousarray(apply_op(masks, op, cell_ids, **params)), masks.dtype)
    del masks

    folder = paths.staged_dir()
    _sweep_staged(folder)
    path = folder / f"{uuid.uuid4().hex}.npy"
    try:
        with open(path, "xb") as f:  # exclusive: never follows or overwrites anything that is there
            np.save(f, out)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
