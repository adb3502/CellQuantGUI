"""Commit a mask the desktop editor saved: the only way an edit reaches a
mask file.

The editor's Rust core writes the whole mask to ``.<mask file>.cq-<pid>-<16 hex>.tmp``
in the mask's own folder (fsynced), then asks the engine to commit it. The
engine checks that the mask on disk is still the one the editor opened
(its size and mtime), replaces it with ``os.replace`` (atomic: readers see the
old file or the new one, never a mix), reloads the in-memory copy that
quantification reads, and records the image as edited and stale.

The temp file is named by the request but must be exactly the expected
sibling of the session's own mask path, so no request can point the engine at
any other file.
"""

from __future__ import annotations

import logging
import os
import re
import stat
import shutil
import threading
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from cellquant.api.schemas.editor import CommitResponse, MaskFingerprint
from cellquant.editor import flags as flags_mod
from cellquant.editor import state

logger = logging.getLogger(__name__)

TMP_NAME = re.compile(r"^\.[^\\/:]+\.cq-\d+-[0-9a-f]{16}\.tmp$")
TRACKED_VIEW_ONLY = "Tracked masks are view-only"
CHANGED_OUTSIDE = "The mask was changed outside the editor since it was opened"
REPLACE_BLOCKED = (
    "The mask file is in use by another program, so the edits were not saved. "
    "They are kept in the editor and saving will be tried again."
)

STATE_UNWRITABLE = "The editor could not record the edit in the project's editor state, so the mask was not saved"

# How long a commit keeps retrying os.replace while another program holds the mask open.
REPLACE_RETRY_SECONDS = 1.0

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def _target_lock(target: Path) -> threading.Lock:
    """One lock per mask file: the fingerprint check and the replace are one step."""
    key = str(target).lower()
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def fingerprint(path: Path) -> MaskFingerprint | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return MaskFingerprint(size=st.st_size, mtime_ns=st.st_mtime_ns)


class Conflict(Exception):
    """The mask changed on disk since the editor opened it."""

    def __init__(self, current: MaskFingerprint | None):
        super().__init__(CHANGED_OUTSIDE)
        self.current = current


def target_path(session, condition: str, base_name: str, kind: str) -> Path:
    cond = session.conditions.get(condition)
    if cond is None:
        raise HTTPException(404, f"No condition {condition}")
    if base_name not in cond.get("image_sets", {}):
        raise HTTPException(404, f"No image set {base_name}")
    if kind == "nuclear":
        return session.get_nuclear_mask_path(condition, base_name)
    if kind == "video":
        return session.get_video_mask_path(condition, base_name)
    return session.get_mask_path(condition, base_name)


def temp_path(target: Path, tmp_name: str) -> Path:
    """The temp file ``tmp_name`` names, if it is the editor's temp file for
    ``target``: ``.<target name>.cq-<pid>-<16 hex>.tmp`` in the same folder,
    and a plain file: not a symbolic link, junction or other reparse point,
    and with no other name (hard link) through which it could be changed once
    it is the mask. Otherwise 400. The output folder is shared, so nothing at
    that name is trusted."""
    expected = re.compile(r"^\." + re.escape(target.name) + r"\.cq-\d+-[0-9a-f]{16}\.tmp$")
    if not TMP_NAME.fullmatch(tmp_name) or not expected.fullmatch(tmp_name):
        raise HTTPException(400, "The temporary mask file name is not the editor's")
    tmp = target.parent / tmp_name
    try:
        st = os.lstat(tmp)
    except FileNotFoundError:
        raise HTTPException(400, "The temporary mask file does not exist")
    reparse = getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if stat.S_ISLNK(st.st_mode) or reparse or not stat.S_ISREG(st.st_mode):
        raise HTTPException(400, "The temporary mask file is a link, not a file")
    if st.st_nlink != 1:
        raise HTTPException(400, "The temporary mask file has other names (hard links)")
    return tmp


def _npy_header(path: Path, with_offset: bool = False):
    """``(shape, fortran_order, dtype)`` from a ``.npy`` header (plus the data
    offset when ``with_offset``); the file is closed after."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            header = np.lib.format.read_array_header_1_0(f)
        else:
            header = np.lib.format.read_array_header_2_0(f)
        return (*header, f.tell()) if with_offset else header


def _check_npy(tmp: Path, target: Path) -> None:
    """The temp file is a 2-D integer ``.npy`` of the mask's shape."""
    try:
        shape, _fortran, dtype, offset = _npy_header(tmp, with_offset=True)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a bad file
        raise HTTPException(400, f"The temporary mask file is not a .npy file: {exc}")
    if len(shape) != 2 or dtype.kind not in "iu":
        raise HTTPException(400, "The temporary mask file is not a 2-D integer mask")
    if tmp.stat().st_size != offset + int(np.prod(shape)) * dtype.itemsize:
        raise HTTPException(400, "The temporary mask file is cut short or too long")
    if target.exists():
        try:
            current_shape, _f, _d = _npy_header(target)
        except Exception:  # noqa: BLE001 - an unreadable target is replaced as asked
            return
        if tuple(current_shape) != tuple(shape):
            raise HTTPException(400, "The temporary mask file has another shape than the mask")


def _clear_renders(session, condition: str, base_name: str) -> None:
    try:
        shutil.rmtree(session.cache_root / "renders" / condition / base_name, ignore_errors=True)
    except Exception:  # noqa: BLE001
        logger.exception("clearing the render cache of %s/%s failed", condition, base_name)


def commit_mask(session, condition: str, base_name: str, kind: str, tmp_name: str,
                base_fingerprint: MaskFingerprint | None, force: bool, login: str) -> CommitResponse:
    """Replace the mask with the editor's temp file. Raises :class:`Conflict`
    when the mask is not the one the editor opened (unless ``force``)."""
    if kind == "tracked":
        raise HTTPException(400, TRACKED_VIEW_ONLY)
    target = target_path(session, condition, base_name, kind)
    tmp = temp_path(target, tmp_name)

    def unchanged():
        # Right before every replace attempt: a writer that does not take this
        # lock (an in-place np.save by a re-segmentation) may have written the
        # mask while the replace waited for a handle to close.
        if not force:
            current = fingerprint(target)
            if current != base_fingerprint:
                raise Conflict(current)

    with _target_lock(target):
        unchanged()
        _check_npy(tmp, target)
        # Marked before the replace: no crash after it leaves an edited mask unmarked.
        try:
            previous = state.begin_save(session, kind, condition, base_name, login)
        except Exception as exc:  # noqa: BLE001
            logger.exception("cannot mark %s/%s as edited", condition, base_name)
            raise HTTPException(503, f"{STATE_UNWRITABLE} ({exc})")
        # Renders are derived, so clearing them early is harmless; doing it
        # before the replace too means an engine that stops right after the
        # replace (the editor then adopts its own file) leaves no stale render.
        _clear_renders(session, condition, base_name)
        try:
            state.replace_retrying(tmp, target, REPLACE_RETRY_SECONDS, before=unchanged)
        except BaseException as exc:
            try:
                state.abandon_save(session, kind, condition, base_name, previous)
            except Exception:  # noqa: BLE001
                logger.exception("taking back the mark of %s/%s failed", condition, base_name)
            if isinstance(exc, PermissionError):
                raise HTTPException(503, REPLACE_BLOCKED)
            raise
        committed = fingerprint(target)

    # The file is committed. Nothing below may turn that into a failure: the
    # editor would retry and find its own save as a conflict.
    try:
        state.settle_save(session, kind, condition, base_name, login)
    except Exception:  # noqa: BLE001 - the pending mark stays: edited and stale either way
        logger.exception("settling the mark of %s/%s failed", condition, base_name)
    n_cells = 0
    try:
        labels = np.load(target)
        ids = np.unique(labels)
        n_cells = int(np.count_nonzero(ids))
        flags_mod.remember_ids(target, ids.tolist())
        if kind == "cell":
            session.masks.setdefault(condition, {})[base_name] = labels
        elif kind == "video":
            session.video_masks.setdefault(condition, {})[base_name] = labels
    except Exception:  # noqa: BLE001
        logger.exception("reloading the committed mask %s failed", target)
    _clear_renders(session, condition, base_name)  # again: one made from the old mask meanwhile

    return CommitResponse(fingerprint=committed, n_cells=n_cells, saved_at=state.now_iso())
