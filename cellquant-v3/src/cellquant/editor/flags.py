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

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from cellquant.editor import state

OUTLIER_PREFIX = "is_outlier_"
QC_REJECTED = "qc_rejected"
STALE_KINDS = ("cell", "nuclear")


def image_is_stale(state, condition: str, base_name: str) -> bool:
    """True when ``state`` (an ``editor.state.EditorState``) lists the image as
    having out-of-date results for its cell or its nuclear mask. A ``pending``
    edited mark (a save that may or may not have replaced the mask) counts:
    the mask may differ from the one that was quantified."""
    for kind in STALE_KINDS:
        if base_name in state.stale.get(kind, {}).get(condition, {}):
            return True
        entry = state.edited.get(kind, {}).get(condition, {}).get(base_name)
        if isinstance(entry, dict) and entry.get("pending"):
            return True
    return False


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


class UnknownImage(LookupError):
    """No such condition or image set in the session."""


def image_flags(session, condition: str, base_name: str) -> dict:
    """The cell list's answer for one image's cell mask: :func:`compute_flags`
    plus ``project_quantified`` (the project has any results at all).

    Results are the session's table, read from the project's results file
    when the session holds none. Raises :class:`UnknownImage`, and
    ``state.StateUnreadable`` when ``state.json`` exists but cannot be read
    (then whether the results are current is unknown).

    Nothing records whether an image was quantified with every cell
    rejected by QC: such an image has no rows, exactly like one that was
    never quantified. ``project_quantified`` lets the UI say which of the
    two it may be instead of claiming "not quantified".
    """
    cond = session.conditions.get(condition)
    if cond is None:
        raise UnknownImage(f"No condition {condition}")
    if base_name not in cond.get("image_sets", {}):
        raise UnknownImage(f"No image set {base_name}")

    results = session.results_df
    if results is None:
        results = session.load_results()
    stale = image_is_stale(state.load_state(session), condition, base_name)

    rows = _image_rows(results, condition, base_name)
    # The mask is read only when its ids decide something: qc_rejected.
    ids: list[int] = []
    if rows is not None and len(rows) and not stale:
        ids = mask_ids(Path(session.get_mask_path(condition, base_name)))
    elif rows is not None and len(rows):
        ids = [int(c) for c in rows["CellID"]]  # outliers only: every row is a cell
    out = compute_flags(results, condition, base_name, ids, stale)
    out["project_quantified"] = results is not None and len(results) > 0
    return out


_IDS_CACHE: "OrderedDict[str, tuple[int, int, list[int]]]" = OrderedDict()
_IDS_CACHE_SIZE = 16
_IDS_LOCK = threading.Lock()
_BAND_PIXELS = 1 << 24


def mask_ids(path: Path) -> list[int]:
    """The nonzero ids of a saved mask, ascending; [] when there is none.

    Read in row bands (a huge mask is never held whole) and remembered per
    file until its size or mtime changes."""
    try:
        st = path.stat()
    except OSError:
        return []
    key = str(path)
    with _IDS_LOCK:
        hit = _IDS_CACHE.get(key)
        if hit is not None and hit[:2] == (st.st_size, st.st_mtime_ns):
            _IDS_CACHE.move_to_end(key)
            return list(hit[2])
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 2:
        return []
    rows = max(1, _BAND_PIXELS // max(1, arr.shape[1]))
    found: set[int] = set()
    for y in range(0, arr.shape[0], rows):
        found.update(int(v) for v in np.unique(np.asarray(arr[y:y + rows])))
    del arr
    found.discard(0)
    ids = sorted(found)
    with _IDS_LOCK:
        _IDS_CACHE[key] = (st.st_size, st.st_mtime_ns, ids)
        _IDS_CACHE.move_to_end(key)
        while len(_IDS_CACHE) > _IDS_CACHE_SIZE:
            _IDS_CACHE.popitem(last=False)
    return list(ids)


def _image_rows(results_df, condition: str, base_name: str) -> Optional["object"]:
    if results_df is None:
        return None
    needed = {"Condition", "ImageSet", "CellID"}
    if not needed.issubset(results_df.columns):
        return None
    sel = (results_df["Condition"] == condition) & (results_df["ImageSet"] == base_name)
    return results_df[sel]
