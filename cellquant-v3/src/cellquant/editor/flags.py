"""Per-cell flags for the editor's cell list: outliers and QC rejections.

Flags are ``"outlier:<x>"`` for every true ``is_outlier_<x>`` column of the
cell's result row, and ``"qc_rejected"`` for a mask cell that has no result
row. :func:`compute_flags` is pure; :func:`image_flags` is the route's entry
point: it reads the results, ``state.json`` and (cached by fingerprint) the
saved mask's ids.

``qc_rejected`` is inferred, so it is only trustworthy while the mask is the
one that was quantified. The image counts as stale (no ``qc_rejected``) when
``state.json`` says it was edited since (or a save is pending), and when the
mask file is newer than the results, or the results cannot be dated: a
re-segmentation outside the editor leaves no mark in ``state.json``.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from cellquant.editor import stale as stale_mod
from cellquant.editor import state
from cellquant.tasks import run_record

OUTLIER_PREFIX = "is_outlier_"
QC_REJECTED = "qc_rejected"
STALE_KINDS = ("cell", "nuclear")


def image_is_stale(editor_state, condition: str, base_name: str) -> bool:
    """True when ``editor_state`` (an ``editor.state.EditorState``) lists the image as
    having out-of-date results for its cell or its nuclear mask. A ``pending``
    edited mark (a save that may or may not have replaced the mask) counts:
    the mask may differ from the one that was quantified."""
    for kind in STALE_KINDS:
        if base_name in editor_state.stale.get(kind, {}).get(condition, {}):
            return True
        entry = editor_state.edited.get(kind, {}).get(condition, {}).get(base_name)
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
    plus

    - ``project_quantified``: the project has CTCF results at all;
    - ``results_source``: ``"ctcf"``, ``"other"`` (results without CTCF
      columns, such as Nellie's alone: no outliers or QC to show) or ``None``;
    - ``results_older_than_mask``: the saved mask is newer than the results
      (or the results cannot be dated), so they do not describe it.

    Raises :class:`UnknownImage`, and ``state.StateUnreadable`` when
    ``state.json`` exists but cannot be read (then whether the results are
    current is unknown).

    ``quantified`` and ``stale`` come from :func:`cellquant.editor.stale.image_status`
    (the run record says when every cell of an image was rejected by QC:
    then every mask cell is ``qc_rejected``). Results that do not vouch for
    the mask by date (:func:`results_cover_mask`: made before the run record,
    or by a writer that leaves none) are stale as well. ``project_quantified``
    still lets the UI tell the two cases apart for results made before the
    run record.
    """
    cond = session.conditions.get(condition)
    if cond is None:
        raise UnknownImage(f"No condition {condition}")
    if base_name not in cond.get("image_sets", {}):
        raise UnknownImage(f"No image set {base_name}")

    results, source = _results(session)
    ctcf = results if source == "ctcf" else None
    # Quantified and stale come from the one place that decides them (run
    # record, quantification manifest, editor marks, re-segmentation).
    status = stale_mod.image_status(session, condition, base_name)
    if status["reason"] == "state_unreadable":
        raise state.StateUnreadable("the editor's state file cannot be read")
    rows = _image_rows(ctcf, condition, base_name)
    # Without a run record, image_status counts any results table's rows;
    # only CTCF rows count here (Nellie's table alone is not quantification).
    recorded = bool(status["quantified"]) and (
        ctcf is not None or run_record.was_quantified(session, condition, base_name) is not None)
    quantified = recorded or (rows is not None and len(rows) > 0)
    mask_path = Path(session.get_mask_path(condition, base_name))
    # Results that cannot vouch for the mask by date (older than it, or not
    # dated at all) stay stale too: results made before the run record, or a
    # writer that leaves no record.
    older = quantified and (status["reason"] in ("mask_changed", "resegmented")
                            or not results_cover_mask(session, condition, base_name, mask_path))
    stale = bool(status["stale"]) or older

    # The mask is read only when its ids decide something: qc_rejected.
    ids: list[int] = []
    if quantified and not stale:
        ids = mask_ids(mask_path)
    elif rows is not None and len(rows) > 0:
        ids = [int(c) for c in rows["CellID"]]  # outliers only: every row is a cell
    out = compute_flags(ctcf, condition, base_name, ids, stale)
    if quantified and not out["quantified"]:
        # The run record says the image was quantified, but the table has no
        # rows for it: with n_measured 0, QC rejected every cell.
        out["quantified"] = True
        if not stale and status["n_measured"] == 0:
            out["flags"] = {int(i): [QC_REJECTED] for i in ids}
    out["project_quantified"] = ctcf is not None and len(ctcf) > 0
    out["results_source"] = source
    out["results_older_than_mask"] = bool(older)
    return out


def results_cover_mask(session, condition: str, base_name: str, mask_path: Path) -> bool:
    """Whether the results were computed after the saved mask was last
    written: the results file's mtime against the mask's. Results that
    cannot be dated (no results file, only a table in memory) do not count.

    A heuristic on file times; a per-run record of which images were
    quantified, and when, is to replace it here."""
    try:
        results_mtime = Path(session.get_results_path()).stat().st_mtime_ns
    except OSError:
        return False
    try:
        mask_mtime = mask_path.stat().st_mtime_ns
    except OSError:
        return True  # no saved mask: nothing newer than the results
    return mask_mtime <= results_mtime


def _results(session):
    """``(table, source)``: the session's results (read from the project when
    the session holds none), and ``"ctcf"`` when they carry CTCF columns,
    ``"other"`` when not (Nellie's table alone), ``None`` when there are none."""
    results = session.results_df
    if results is None:
        results = session.load_results()
    if results is None or len(results) == 0:
        return None, None
    if any(str(c).endswith("_CTCF") for c in results.columns):
        return results, "ctcf"
    return results, "other"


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
    for _ in range(3):
        found = _scan_ids(path)
        try:
            after = path.stat()
        except OSError:
            return []
        if (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
            break
        st = after  # replaced while it was read: read the new file
    if found is None:
        return []
    found.discard(0)
    ids = sorted(found)
    remember_ids(path, ids, st)
    return list(ids)


def remember_ids(path: Path, ids: list[int], st: os.stat_result | None = None) -> None:
    """Record the ids of the mask file as it is now (a commit knows them already, so the flags asked for
    right after a save do not read a 1 GB mask again)."""
    try:
        st = st or path.stat()
    except OSError:
        return
    with _IDS_LOCK:
        _IDS_CACHE[str(path)] = (st.st_size, st.st_mtime_ns, sorted(int(i) for i in ids if int(i) != 0))
        _IDS_CACHE.move_to_end(str(path))
        while len(_IDS_CACHE) > _IDS_CACHE_SIZE:
            _IDS_CACHE.popitem(last=False)


def _scan_ids(path: Path) -> set[int] | None:
    """Every value of a 2-D C-order ``.npy`` (None for any other layout), read in row bands, each through
    its own short-lived handle. Nothing is held between bands: the editor's commit replaces the mask
    with ``os.replace``, which an open handle or a memory map blocks on Windows, and it retries for only
    a second, while a scan of a 16384² mask takes seconds (a memory map held the file for all of it, and
    every commit during a scan failed with 503)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        offset = f.tell()
    if len(shape) != 2 or fortran or dtype.hasobject:
        return None
    height, width = shape
    rows = max(1, _BAND_PIXELS // max(1, width))
    found: set[int] = set()
    for y in range(0, height, rows):
        band = _read_band(path, offset + y * width * dtype.itemsize, dtype, min(rows, height - y) * width)
        found.update(int(v) for v in np.unique(band))
    return found


def _read_band(path: Path, at: int, dtype: np.dtype, count: int) -> np.ndarray:
    """`count` values from byte `at`; the file is closed again before this returns."""
    with open(path, "rb") as f:
        f.seek(at)
        return np.fromfile(f, dtype=dtype, count=count)


def _image_rows(results_df, condition: str, base_name: str) -> Optional["object"]:
    if results_df is None:
        return None
    needed = {"Condition", "ImageSet", "CellID"}
    if not needed.issubset(results_df.columns):
        return None
    sel = (results_df["Condition"] == condition) & (results_df["ImageSet"] == base_name)
    return results_df[sel]
