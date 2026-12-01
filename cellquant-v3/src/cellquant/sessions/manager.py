"""Session lifecycle management."""

import atexit
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, Optional, Set, Tuple

from cellquant.sessions.models import Session
from cellquant.sessions.project_lock import LOCK_NAME, OWNER_NAME, ProjectLock

# Lock bookkeeping files live inside the output folder but belong to the lock,
# never to the analysis: they are not moved or deleted with its contents.
LOCK_FILES = frozenset({LOCK_NAME, OWNER_NAME})


def _dir_key(directory: Path) -> str:
    """One key per folder however it was spelled (case, slashes, ..)."""
    return os.path.normcase(os.path.abspath(str(directory)))


class SessionManager:
    """Create, retrieve, and clean up user sessions."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or (Path.home() / ".cellquant" / "sessions")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: Dict[str, Session] = {}
        self._last_access: Dict[str, float] = {}
        # One ProjectLock per output folder this engine may write, shared by
        # every session of this engine that has that folder open.
        self._project_locks: Dict[str, Tuple[ProjectLock, Set[str]]] = {}
        self._locks_guard = threading.Lock()
        atexit.register(self.release_all_locks)

    def create_session(self, output_dir: Path | None = None, login: str | None = None) -> Session:
        """A new session. With ``output_dir`` (a project's output folder) it
        claims that folder's project lock, or opens read-only if it cannot."""
        session_id = uuid.uuid4().hex[:8]
        if output_dir is not None:
            session = Session(id=session_id, directory=output_dir)
            self._claim(session, output_dir, login)
        else:
            session_dir = self.base_dir / session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            session = Session(id=session_id, directory=session_dir)

        self._sessions[session_id] = session
        self._last_access[session_id] = time.time()
        return session

    def move_session(
        self,
        session: Session,
        new_dir: Path,
        login: str | None = None,
        carry: Optional[Callable[[Path, Path], None]] = None,
    ) -> bool:
        """Point ``session`` at another output folder, swapping project locks.

        The new folder is claimed first; only if this session may write it is
        ``carry(old_dir, new_dir)`` called to bring the existing work along.
        The old folder's lock is let go afterwards (kept while other sessions
        here still use it). Returns whether the session may write the new folder.
        """
        old_dir = session.directory
        if _dir_key(old_dir) == _dir_key(new_dir):
            session.directory = new_dir
            return not session.read_only
        old_lock = session._project_lock
        self._claim(session, new_dir, login)
        session.directory = new_dir
        try:
            if not session.read_only and carry is not None:
                carry(old_dir, new_dir)
        finally:
            self._drop(old_lock, session.id)
        return not session.read_only

    def _claim(self, session: Session, directory: Path, login: str | None) -> None:
        from cellquant.auth.current import get_current_login

        key = _dir_key(directory)
        with self._locks_guard:
            entry = self._project_locks.get(key)
            if entry is not None:
                entry[1].add(session.id)
                lock = entry[0]
            else:
                lock = ProjectLock(directory)
                if lock.acquire(login or get_current_login()):
                    self._project_locks[key] = (lock, {session.id})
                else:
                    session._project_lock = None
                    session.read_only = True
                    if lock.not_writable:
                        session.locked_by = None
                    else:
                        note = lock.owner() or {}
                        session.locked_by = note.get("login") or "unknown"
                    return
        session._project_lock = lock
        session.read_only = False
        session.locked_by = None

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

    def shares_directory(self, session: Session) -> bool:
        """Whether another session of this engine has the same folder open."""
        key = _dir_key(session.directory)
        return any(
            s is not session and _dir_key(s.directory) == key
            for s in self._sessions.values()
        )

    def release_all_locks(self) -> None:
        with self._locks_guard:
            entries = list(self._project_locks.values())
            self._project_locks.clear()
        for lock, _ in entries:
            lock.release()

    def find_session(self, session_id: str) -> Optional[Session]:
        """Look a session up without counting it as used."""
        return self._sessions.get(session_id)

    def get_session(self, session_id: str) -> Optional[Session]:
        self._last_access[session_id] = time.time()
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str] = None) -> Session:
        if session_id and session_id in self._sessions:
            self._last_access[session_id] = time.time()
            return self._sessions[session_id]
        return self.create_session()

    def delete_session(self, session_id: str):
        session = self._sessions.pop(session_id, None)
        self._last_access.pop(session_id, None)
        if session is None:
            return
        self._unclaim(session)
        # A read-only session's folder belongs to whoever holds it, and a
        # folder another session here still uses is not this session's to remove.
        if session.read_only or self.shares_directory(session):
            return
        if session.directory.exists():
            shutil.rmtree(session.directory, ignore_errors=True)

    def cleanup_sync(self, max_age_hours: int = 24) -> int:
        """Remove sessions older than max_age_hours. Returns count removed."""
        now = time.time()
        cutoff = max_age_hours * 3600
        stale = [
            sid for sid, t in self._last_access.items() if (now - t) > cutoff
        ]
        for sid in stale:
            self.delete_session(sid)

        # Also clean orphaned directories on disk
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

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)
