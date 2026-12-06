"""Nucleus-only and cytoplasm-only measurements of one marker per cell.

For a cell with area ``A`` and summed intensity ``I``, its nuclear region
(the cell's pixels inside any nucleus) with area ``A_n`` and summed intensity
``I_n``, and background ``b`` (the cell's own where the method is local):

    Nuc_Area      = A_n
    Nuc_CTCF      = I_n - A_n*b              Nuc_Mean  = Nuc_CTCF / A_n
    Cyto_Area     = A - A_n
    Cyto_CTCF     = (I - I_n) - (A - A_n)*b  Cyto_Mean = Cyto_CTCF / (A - A_n)
    NucCyto_Ratio = Nuc_Mean / Cyto_Mean
    has_nucleus   = A_n > 0

Values are not clamped at zero: a negative value says the region is at or
below the background, and clamping would bias means. Empty (NaN), never
zero, where a value does not exist: every region value of a cell without a
nucleus, the cytoplasm values of a cell its nucleus covers entirely, and
the ratio when the cytoplasmic mean is not positive.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from cellquant.core.quantification.ctcf import nuclear_region_stats


def region_measurements(
    marker_image: np.ndarray,
    cell_masks: np.ndarray,
    nuclear_masks: Optional[np.ndarray],
    cell_labels: np.ndarray,
    background: float,
    *,
    per_cell_backgrounds: Optional[np.ndarray] = None,
    nuclear: bool = False,
    cyto: bool = False,
) -> Dict[str, np.ndarray]:
    """The region columns of one marker (without the marker prefix), one
    entry per ``cell_labels``. Keys: ``Nuc_*`` when ``nuclear``, ``Cyto_*``
    when ``cyto``, ``NucCyto_Ratio`` when both, ``Nuc_Area`` and
    ``has_nucleus`` when either. ``nuclear_masks=None`` means no nuclei were
    found for this image: every cell is then without a nucleus."""
    if not (nuclear or cyto):
        return {}
    cell_labels = np.asarray(cell_labels)
    n = len(cell_labels)
    marker_f = np.asarray(marker_image).astype(np.float64, copy=False)
    b = (np.asarray(per_cell_backgrounds, dtype=np.float64) if per_cell_backgrounds is not None
         else np.full(n, float(background)))

    if nuclear_masks is None:
        nuc_i, nuc_a = np.zeros(n), np.zeros(n)
    else:
        nuc_i, nuc_a = nuclear_region_stats(marker_f, cell_masks, nuclear_masks, cell_labels)
    has = nuc_a > 0

    out: Dict[str, np.ndarray] = {"Nuc_Area": np.where(has, nuc_a, np.nan)}
    nuc_mean = None
    if nuclear:
        nuc_ctcf = np.full(n, np.nan)
        nuc_ctcf[has] = nuc_i[has] - nuc_a[has] * b[has]
        nuc_mean = np.full(n, np.nan)
        nuc_mean[has] = nuc_ctcf[has] / nuc_a[has]
        out["Nuc_CTCF"] = nuc_ctcf
        out["Nuc_Mean"] = nuc_mean
    if cyto:
        # The whole cell's sums, by the same one-pass helper (the cell is its own "nucleus").
        cell_i, cell_a = nuclear_region_stats(marker_f, cell_masks, cell_masks, cell_labels)
        cyto_a = cell_a - nuc_a
        ok = has & (cyto_a > 0)
        cyto_area = np.where(ok, cyto_a, np.nan)  # empty (as {marker}_CytoArea) when there is no cytoplasm
        cyto_ctcf = np.full(n, np.nan)
        cyto_ctcf[ok] = (cell_i[ok] - nuc_i[ok]) - cyto_a[ok] * b[ok]
        cyto_mean = np.full(n, np.nan)
        cyto_mean[ok] = cyto_ctcf[ok] / cyto_a[ok]
        out["Cyto_Area"] = cyto_area
        out["Cyto_CTCF"] = cyto_ctcf
        out["Cyto_Mean"] = cyto_mean
        if nuclear:
            ratio = np.full(n, np.nan)
            good = ok & (cyto_mean > 0)
            ratio[good] = nuc_mean[good] / cyto_mean[good]
            out["NucCyto_Ratio"] = ratio
    out["has_nucleus"] = has
    return out
