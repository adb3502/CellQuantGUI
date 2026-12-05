"""Every engine write of a mask file other than the editor's commit.

The editor's commit (``editor.commit``) holds a lock per mask file while it
checks the mask's fingerprint and replaces it. The writers here take the same
lock, so a commit and another write of the same mask never interleave. Each
write goes to an exclusively created temp file that replaces the mask in one
step: the editor's checked reads and its commit then see that the file
changed (a new size/mtime) and report a conflict instead of mixing old and new.

* :func:`write_generated` (segmentation, video ROIs): re-checks under the
  lock that the mask was not edited in the editor, and writes nothing when it
  was, unless the caller has the person's explicit, per-run permission.
* :func:`write_hand_edit` (a mask written by hand outside the editor's
  commit): a hand edit, so it is marked edited and stale like a commit.

Both retire the ImageJ RoiSet beside the mask (:func:`cellquant.editor.roiset.retire_for_mask`):
it describes cells that are gone.
"""
from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path

import numpy as np

from cellquant.editor import state
from cellquant.editor.commit import _target_lock
from cellquant.editor.stale import is_edited, mask_path_of

logger = logging.getLogger(__name__)

# How long a write waits for another program's handle on the mask to close.
WRITE_RETRY_SECONDS = 10.0


def _replace_with(path: Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.w-{os.getpid()}-{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, array)
            f.flush()
            os.fsync(f.fileno())
        state.replace_retrying(tmp, path, WRITE_RETRY_SECONDS)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _retire_roiset(path: Path) -> None:
    """The RoiSet beside a mask this module just replaced describes the old
    cells: remove it, or set it aside when someone changed it (M-IJ6). A
    failure here is logged, never undoes the write: the import also refuses
    to take a RoiSet written from another mask for current."""
    from cellquant.editor import roiset
    try:
        roiset.retire_for_mask(path)
    except Exception:  # noqa: BLE001
        logger.warning("could not retire the RoiSet beside %s", path.name, exc_info=True)


def write_generated(session, kind: str, condition: str, base_name: str, array,
                    allow_edited: bool = False):
    """Replace the ``kind`` mask of this image with ``array``, unless it was
    edited in the editor (an edited mark, pending or settled, or a journal;
    an unreadable state counts as edited) and ``allow_edited`` is False.
    Returns the written file's fingerprint (``{"size", "mtime_ns"}``, taken
    under the lock), or None when nothing was written."""
    from cellquant.tasks.frames import file_fp

    path = mask_path_of(session, kind, condition, base_name)
    with _target_lock(path):
        if not allow_edited and is_edited(session, [kind], condition, base_name):
            return None
        _replace_with(path, array)
        fp = file_fp(path) or {"size": -1, "mtime_ns": -1}
        _retire_roiset(path)
        return fp


def write_hand_edit(session, condition: str, base_name: str, array, login: str | None) -> None:
    """Replace the cell mask with a hand edit made outside the desktop editor,
    marking it edited and stale the way the editor's commit does (before the
    replace, so no crash leaves it unmarked). Raises when the mark cannot be
    written; the mask is then untouched."""
    path = mask_path_of(session, "cell", condition, base_name)
    who = login or "unknown"
    with _target_lock(path):
        previous = state.begin_save(session, "cell", condition, base_name, who)
        try:
            _replace_with(path, array)
        except BaseException:
            try:
                state.abandon_save(session, "cell", condition, base_name, previous)
            except Exception:  # noqa: BLE001 - the pending mark stays: edited and stale either way
                pass
            raise
        _retire_roiset(path)
    try:
        state.settle_save(session, "cell", condition, base_name, who)
    except Exception:  # noqa: BLE001 - the pending mark stays: edited and stale either way
        pass
