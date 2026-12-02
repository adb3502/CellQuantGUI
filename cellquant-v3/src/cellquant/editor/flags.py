"""Per-cell flags for the editor's cell list: outliers and QC rejections.

Pure functions over a results table and a mask's cell ids; the HTTP route that
serves them lives elsewhere. Flags are ``"outlier:<x>"`` for every true
``is_outlier_<x>`` column of the cell's result row, and ``"qc_rejected"`` for a
mask cell that has no result row.

``qc_rejected`` is inferred, so it is only trustworthy while the mask is the
one that was quantified. Once the image's quantification is stale (it was
edited since), a cell without a row may simply be new, so no ``qc_rejected``
is reported for a stale image.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

OUTLIER_PREFIX = "is_outlier_"
QC_REJECTED = "qc_rejected"
STALE_KINDS = ("cell", "nuclear")


def image_is_stale(state, condition: str, base_name: str) -> bool:
    """True when ``state`` (an ``editor.state.EditorState``) lists the image as
    having out-of-date results for its cell or its nuclear mask."""
    return any(
        base_name in state.stale.get(kind, {}).get(condition, {}) for kind in STALE_KINDS
    )


def compute_flags(
    results_df,
    condition: str,
    base_name: str,
    mask_ids: Iterable[int],
    stale: bool,
) -> dict:
    """``{"quantified": bool, "stale": bool, "flags": {cell_id: [flag, ...]}}``.

    ``results_df`` is the session results table (or ``None``); its rows for
    this image are those with ``Condition == condition`` and
    ``ImageSet == base_name``. An image with no such rows is not quantified and
    gets no flags. Flags are only reported for ids in ``mask_ids``.
    """
    rows = _image_rows(results_df, condition, base_name)
    if rows is None or len(rows) == 0:
        return {"quantified": False, "stale": bool(stale), "flags": {}}

    in_mask = {int(i) for i in np.asarray(list(mask_ids)).ravel() if int(i) != 0}
    flags: dict[int, list[str]] = {}

    outlier_cols = [c for c in rows.columns if str(c).startswith(OUTLIER_PREFIX)]
    cell_ids = rows["CellID"].astype(int).to_numpy()
    for col in outlier_cols:
        name = f"outlier:{str(col)[len(OUTLIER_PREFIX):]}"
        hit = rows[col].fillna(False).astype(bool).to_numpy()
        for cid in cell_ids[hit]:
            cid = int(cid)
            if cid in in_mask:
                flags.setdefault(cid, []).append(name)

    if not stale:
        quantified_ids = {int(c) for c in cell_ids}
        for cid in sorted(in_mask - quantified_ids):
            flags[cid] = [QC_REJECTED]

    return {"quantified": True, "stale": bool(stale), "flags": dict(sorted(flags.items()))}


def _image_rows(results_df, condition: str, base_name: str) -> Optional["object"]:
    if results_df is None:
        return None
    needed = {"Condition", "ImageSet", "CellID"}
    if not needed.issubset(results_df.columns):
        return None
    sel = (results_df["Condition"] == condition) & (results_df["ImageSet"] == base_name)
    return results_df[sel]
