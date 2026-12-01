"""A label next to an OS file lock saying who holds it.

The lock itself is what protects the resource: the OS drops it when the
holder's process dies. The note is only for people ("in use by alice"), so a
note whose lock is free was left by a process that died or is just leaving,
and is ignored. Shared by the GPU queue and the per-project lock.
"""

from __future__ import annotations

import getpass
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from filelock import FileLock, Timeout

log = logging.getLogger(__name__)


def windows_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USERNAME", "unknown")


def write_note(path: Path, note: dict) -> None:
    """Publish the note, replacing any note left by a dead process.

    Written to a temp file and moved into place so readers never see half a
    note. On Windows the move fails while a reader has the old note open, so
    retry briefly, then fall back to overwriting in place.
    """
    data = json.dumps(note)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(data, encoding="utf-8")
        for _ in range(50):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.01)
        tmp.unlink(missing_ok=True)
        path.write_text(data, encoding="utf-8")
    except OSError as exc:
        # The note is only a label; the lock itself is what protects.
        log.warning("Could not write lock holder note %s: %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def clear_note(path: Path) -> None:
    for _ in range(50):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:  # a reader has it open right now
            time.sleep(0.01)
        except OSError:
            break
    # Left behind, it is stale (the lock is about to be free) and ignored.


def lock_is_free(lock_path: Path) -> bool:
    """True if nobody holds the lock. Takes it for an instant at most.

    A fresh FileLock object has its own OS handle, so a lock this process
    holds looks taken, exactly as it does to another process.
    """
    probe = FileLock(str(lock_path))
    try:
        probe.acquire(timeout=0)
    except Timeout:
        return False
    probe.release()
    return True


def read_note(note_path: Path, lock_path: Path) -> Optional[dict]:
    """The holder note, or None if the lock is free or the note unreadable."""
    try:
        note = json.loads(note_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict):
        return None
    if lock_is_free(lock_path):
        return None
    return note
