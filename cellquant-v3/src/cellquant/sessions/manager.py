"""Session lifecycle management."""

import atexit
import os
import shutil
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Callable, Dict, Optional, Set, Tuple

from cellquant.sessions.models import Session
from cellquant.sessions.project_lock import LOCK_NAME, OWNER_NAME, ProjectLock

# Lock bookkeeping files live inside the output folder but belong to the lock,
# never to the analysis: they are not moved or deleted with its contents.
LOCK_FILES = frozenset({LOCK_NAME, OWNER_NAME})

# How long to wait for a just-started holder to publish its note before
# reporting it as "unknown".
_OWNER_NOTE_WAIT = 1.0


class SessionBusy(Exception):
    """The session still has tasks queued or running."""


class ProjectUnavailable(Exception):
    """Another engine holds the output folder, or it cannot be written.

    ``locked_by`` names the holder; None means the folder is not writable.
    """

    def __init__(self, locked_by: Optional[str]):
        super().__init__(locked_by or "not writable")
        self.locked_by = locked_by


def _dir_key(directory: Path) -> str:
    """One key per folder however it was spelled (case, slashes, ..)."""
    return os.path.normcase(os.path.abspath(str(directory)))


def _is_inside(path: Path, root: Path) -> bool:
    path_key, root_key = _dir_key(path), _dir_key(root)
    return path_key != root_key and path_key.startswith(root_key.rstrip(os.sep) + os.sep)


def _release_at_exit(manager_ref: "weakref.ref[SessionManager]") -> None:
    manager = manager_ref()
    if manager is not None:
        manager.release_all_locks()


class SessionManager:
    """Create, retrieve, and close user sessions.

    A session opened on a project output folder shares this engine's lock on
    that folder; the lock is released when the last such session closes.
    Closing a session never deletes anything in a project output folder.
    """

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        is_busy: Optional[Callable[[str], bool]] = None,
        is_active: Optional[Callable[[str], bool]] = None,
        cancel_background: Optional[Callable[[str], None]] = None,
        lock: Optional[threading.RLock] = None,
    ):
        self.base_dir = base_dir or (Path.home() / ".cellquant" / "sessions")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # From the task queue: whether a session has tasks queued or running;
        # whether it has any unfinished work at all (tasks or background jobs
        # such as preview pre-rendering); and how to stop its background jobs.
        self.is_busy: Callable[[str], bool] = is_busy or (lambda session_id: False)
        self.is_active: Callable[[str], bool] = is_active or self.is_busy
        self.cancel_background: Callable[[str], None] = (
            cancel_background or (lambda session_id: None))
        self._sessions: Dict[str, Session] = {}
        self._last_access: Dict[str, float] = {}
        # Sessions to close as soon as their last task finishes.
        self._closing: Set[str] = set()
        # Closed sessions whose background jobs have not stopped yet: their
        # project lock is let go when the last one finishes.
        self._pending_release: Dict[str, Session] = {}
        # Shared with the task queue (see TaskQueue.submit), so admitting a
        # task and closing its session cannot interleave.
        self._sessions_guard = lock or threading.RLock()
        # One ProjectLock per output folder this engine may write, shared by
        # every session of this engine that has that folder open.
        self._project_locks: Dict[str, Tuple[ProjectLock, Set[str]]] = {}
        self._locks_guard = threading.Lock()
        atexit.register(_release_at_exit, weakref.ref(self))

    # ── Creating and moving ─────────────────────────────────

    def create_session(self, output_dir: Path | None = None, login: str = "unknown") -> Session:
        """A new session. With ``output_dir`` (a project's output folder) it
        claims that folder's project lock as ``login``, or opens read-only."""
        session_id = uuid.uuid4().hex[:8]
        if output_dir is not None:
            session = Session(id=session_id, directory=output_dir)
            lock, locked_by = self._take(output_dir, session_id, login)
            self._apply(session, lock, locked_by)
        else:
            session_dir = self.base_dir / session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            session = Session(id=session_id, directory=session_dir)

        with self._sessions_guard:
            self._sessions[session_id] = session
            self._last_access[session_id] = time.time()
        return session

    def move_session(
        self,
        session: Session,
        new_dir: Path,
        login: str,
        carry: Optional[Callable[[Path, Path], None]] = None,
    ) -> None:
        """Point ``session`` at another output folder, all or nothing.

        Raises ``SessionBusy`` while the session has tasks (they would split
        their output across two folders), and ``ProjectUnavailable`` if the new
        folder is held elsewhere or not writable; either way the session is
        left exactly as it was, still holding its lock. Otherwise the new
        folder's lock is taken first, ``carry(old_dir, new_dir)`` brings the
        existing work along, and only then is the old lock let go.
        """
        if self.is_busy(session.id):
            raise SessionBusy()
        old_dir = session.directory
        if _dir_key(old_dir) == _dir_key(new_dir):
            session.directory = new_dir
            return
        new_lock, locked_by = self._take(new_dir, session.id, login)
        if new_lock is None:
            raise ProjectUnavailable(locked_by)
        old_lock = session._project_lock
        try:
            if carry is not None:
                carry(old_dir, new_dir)
        except BaseException:
            self._drop(new_lock, session.id)
            raise
        self._apply(session, new_lock, None)
        session.directory = new_dir
        self._drop(old_lock, session.id)

    # ── Locks ───────────────────────────────────────────────

    def _take(
        self, directory: Path, session_id: str, login: str
    ) -> Tuple[Optional[ProjectLock], Optional[str]]:
        """Join or take this engine's lock on ``directory`` for ``session_id``.

        Returns ``(lock, None)`` on success, or ``(None, locked_by)`` where
        ``locked_by`` names the holder, or is None if the folder is not writable.
        """
        key = _dir_key(directory)
        with self._locks_guard:
            entry = self._project_locks.get(key)
            if entry is not None:
                entry[1].add(session_id)
                return entry[0], None
            lock = ProjectLock(directory)
            deadline = time.monotonic() + _OWNER_NOTE_WAIT
            while True:
                if lock.acquire(login):
                    self._project_locks[key] = (lock, {session_id})
                    return lock, None
                if lock.not_writable:
                    return None, None
                note = lock.owner()
                if note and note.get("login"):
                    return None, note["login"]
                # Held, but the holder has not written its note yet (or just
                # let go): look again briefly rather than name nobody.
                if time.monotonic() >= deadline:
                    return None, "unknown"
                time.sleep(0.02)

    @staticmethod
    def _apply(session: Session, lock: Optional[ProjectLock], locked_by: Optional[str]) -> None:
        session._project_lock = lock
        session.read_only = lock is None
        session.locked_by = None if lock is not None else locked_by

    def _drop(self, lock: Optional[ProjectLock], session_id: str) -> None:
        """``session_id`` no longer uses ``lock``; release it if nobody does."""
        if lock is None:
            return
        key = _dir_key(lock.output_dir)
        with self._locks_guard:
            entry = self._project_locks.get(key)
            if entry is None or entry[0] is not lock:
                return
            entry[1].discard(session_id)
            if entry[1]:
                return
            del self._project_locks[key]
        lock.release()

    def _unclaim(self, session: Session) -> None:
        lock, session._project_lock = session._project_lock, None
        self._drop(lock, session.id)

    def release_all_locks(self) -> None:
        with self._locks_guard:
            entries = list(self._project_locks.values())
            self._project_locks.clear()
        for lock, _ in entries:
            lock.release()

    # ── Closing ─────────────────────────────────────────────

    def close_session(self, session_id: str) -> bool:
        """Forget a session and let go of its project lock. Deletes nothing.

        Returns False (and changes nothing) while it has tasks queued or
        running. Closing an unknown session is a no-op that returns True.
        """
        with self._sessions_guard:
            if self.is_busy(session_id):
                return False
            self._closing.discard(session_id)
            session = self._sessions.pop(session_id, None)
            self._last_access.pop(session_id, None)
            if session is None:
                return True
            if self.is_active(session_id):
                # Only background jobs left (previews): stop them, and let go
                # of the folder once nothing writes into it any more.
                self.cancel_background(session_id)
                self._pending_release[session_id] = session
            else:
                self._unclaim(session)
        return True

    def admits(self, session_id: str) -> bool:
        """Whether a session still takes new tasks (open and not closing)."""
        with self._sessions_guard:
            return session_id in self._sessions and session_id not in self._closing

    def close_others(self, keep_session_id: str) -> None:
        """Close every session but one; a busy one closes when its tasks end.

        One engine serves one window showing one project, so opening a project
        retires the rest and frees their folders for other people.
        """
        with self._sessions_guard:
            others = [sid for sid in self._sessions if sid != keep_session_id]
            for sid in others:
                # Mark first, then check: a task that finishes in between
                # finds the mark and closes the session itself.
                self._closing.add(sid)
                self.close_session(sid)

    def session_idle(self, session_id: str) -> None:
        """The task queue's call when a session's last task has finished."""
        with self._sessions_guard:
            if session_id in self._closing:
                self.close_session(session_id)
            pending = self._pending_release.get(session_id)
            if pending is not None and not self.is_active(session_id):
                del self._pending_release[session_id]
                self._unclaim(pending)

    def shares_directory(self, session: Session) -> bool:
        """Whether another session of this engine has the same folder open."""
        key = _dir_key(session.directory)
        with self._sessions_guard:
            return any(
                s is not session and _dir_key(s.directory) == key
                for s in self._sessions.values()
            )

    def delete_session(self, session_id: str):
        """Close a session and remove its scratch folder.

        Only a folder this manager created under ``base_dir`` is ever removed:
        a project output folder holds a lab's masks and results.
        """
        with self._sessions_guard:
            self._closing.discard(session_id)
            session = self._sessions.pop(session_id, None)
            self._last_access.pop(session_id, None)
        if session is None:
            return
        self._unclaim(session)
        if not _is_inside(session.directory, self.base_dir) or self.shares_directory(session):
            return
        if session.directory.exists():
            shutil.rmtree(session.directory, ignore_errors=True)

    def cleanup_sync(self, max_age_hours: int = 24) -> int:
        """Remove sessions older than max_age_hours. Returns count removed.

        Project output folders are never deleted; see ``delete_session``.
        """
        now = time.time()
        cutoff = max_age_hours * 3600
        stale = [
            sid for sid, t in self._last_access.items() if (now - t) > cutoff
        ]
        for sid in stale:
            self.delete_session(sid)

        # Also clean orphaned scratch directories under base_dir
        count = len(stale)
        if self.base_dir.exists():
            for d in self.base_dir.iterdir():
                if d.is_dir() and d.name not in self._sessions:
                    # Check age by directory mtime
                    age = now - d.stat().st_mtime
                    if age > cutoff:
                        shutil.rmtree(d, ignore_errors=True)
                        count += 1
        return count

    # ── Lookup ──────────────────────────────────────────────

    def find_session(self, session_id: str) -> Optional[Session]:
        """Look a session up without counting it as used."""
        return self._sessions.get(session_id)

    def get_session(self, session_id: str) -> Optional[Session]:
        """An open session; one being closed is no longer served."""
        if session_id in self._closing:
            return None
        session = self._sessions.get(session_id)
        if session is not None:
            self._last_access[session_id] = time.time()
        return session

    def get_or_create(self, session_id: Optional[str] = None) -> Session:
        if session_id and session_id in self._sessions:
            self._last_access[session_id] = time.time()
            return self._sessions[session_id]
        return self.create_session()

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)
