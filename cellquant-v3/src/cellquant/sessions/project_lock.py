"""One writer per project output folder, across every engine process.

A project is a data folder plus its ``<folder>_output``. Each signed-in
Windows session runs its own engine, so two engines could otherwise write the
same masks and results at once. The first engine to open the output folder
holds an OS file lock on ``.cellquant.lock`` inside it; any other engine opens
the project read-only. The OS drops the lock when the holder dies, so a
crashed engine never leaves the folder stuck.

``.cellquant.owner.json`` names the holder so the read-only window can say
who has it open. Like the GPU holder note it is only a label: a note whose
lock is free is stale and ignored.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from filelock import FileLock, Timeout

from cellquant.core import lock_note

LOCK_NAME = ".cellquant.lock"
OWNER_NAME = ".cellquant.owner.json"


def _can_write(directory: Path) -> bool:
    """Whether a new file can be created in ``directory``.

    ``os.access`` only reads the read-only attribute on Windows and says
    nothing about ACLs on a network share, so actually try.
    """
    probe = directory / f".cellquant.probe.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    os.close(fd)
    try:
        probe.unlink()
    except OSError:
        pass
    return True


class ProjectLock:
    """The write lock on one project output folder."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.lock_path = self.output_dir / LOCK_NAME
        self.owner_path = self.output_dir / OWNER_NAME
        # Not thread-local: the lock is taken while serving a request and let
        # go from another thread (another request, or exit).
        self._lock = FileLock(str(self.lock_path), thread_local=False)
        self.held = False
        # Set by acquire(): True when the folder cannot be written at all
        # (e.g. a share this Windows account may only read), as opposed to
        # being held by someone else.
        self.not_writable = False

    def acquire(self, login: str) -> bool:
        """Take the lock without waiting. False if held elsewhere or unwritable."""
        if self.held:
            return True
        self.not_writable = False
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._lock.acquire(timeout=0)
        except Timeout:
            # filelock reports "access denied" on the lock file the same way
            # as "locked by another process"; tell the two apart.
            self.not_writable = not _can_write(self.output_dir)
            return False
        except OSError:
            self.not_writable = True
            return False
        self.held = True
        lock_note.write_note(self.owner_path, {
            "login": login,
            "windows_user": lock_note.windows_user(),
            "pid": os.getpid(),
            "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        return True

    def owner(self) -> Optional[dict]:
        """The holder note, or None when the lock is free (stale note ignored)."""
        return lock_note.read_note(self.owner_path, self.lock_path)

    def release(self) -> None:
        if not self.held:
            return
        # Clear the note before unlocking: once unlocked, the next holder may
        # already have written its own note, which must not be deleted.
        lock_note.clear_note(self.owner_path)
        self._lock.release()
        self.held = False
