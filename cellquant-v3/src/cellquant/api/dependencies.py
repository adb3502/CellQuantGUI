"""FastAPI dependency injection."""

import threading

from fastapi import Request, HTTPException

from cellquant.sessions.manager import SessionManager
from cellquant.sessions.models import Session
from cellquant.tasks.queue import TaskQueue

# Singletons - initialized by app factory
_session_manager: SessionManager | None = None
_task_queue: TaskQueue | None = None


def init_dependencies():
    global _session_manager, _task_queue
    # One lock for both, so a task is either admitted before its session
    # closes (and keeps it open) or refused.
    lock = threading.RLock()
    _task_queue = TaskQueue(max_workers=2, lock=lock)
    _session_manager = SessionManager(
        is_busy=_task_queue.session_busy,
        is_active=_task_queue.session_active,
        cancel_background=_task_queue.cancel_background,
        lock=lock,
    )
    # A session closed while busy finishes closing when its last work ends,
    # and a session being closed takes no new tasks.
    _task_queue.on_session_idle = _session_manager.session_idle
    _task_queue.admit = _session_manager.admits


def get_session_manager() -> SessionManager:
    if _session_manager is None:
        raise RuntimeError("Dependencies not initialized")
    return _session_manager


def get_task_queue() -> TaskQueue:
    if _task_queue is None:
        raise RuntimeError("Dependencies not initialized")
    return _task_queue


def get_session(session_id: str) -> Session:
    """The session a request addresses. The one place a route turns an id
    into a Session, and so where a change to a read-only project is refused."""
    from cellquant.api.read_only import enforce_writable

    manager = get_session_manager()
    session = manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    enforce_writable(session)
    return session
