"""Refuse every change to a project that is open read-only.

A session opens read-only when another engine holds its output folder or the
folder cannot be written. The refusal happens where a handler turns a session
id into a ``Session`` (``api.dependencies.get_session``), so the check and the
action use the same id, parsed once by FastAPI, wherever the route takes it:
path, query or body. Guessing the id from the raw request instead (content
types, encodings) can always be fooled.

The ASGI middleware here only records what kind of request is being served:
its HTTP method and whether the route is exempt. Code that runs outside a
request (task workers, preview threads) sees no request and is never refused:
it holds ``Session`` objects directly. WebSockets are reads.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, HTTPException

API_PREFIX = "/api/v1/"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
STATUS = 423


@dataclass(frozen=True)
class RequestKind:
    method: str
    exempt: bool


_current_request: ContextVar[Optional[RequestKind]] = ContextVar(
    "cellquant_request_kind", default=None)


def detail_for(locked_by: str | None) -> str:
    """The refusal text. The frontend shows it as is."""
    if locked_by:
        return f"Project is open read-only — in use by {locked_by}"
    return "Project is open read-only — the output folder is not writable"


def is_exempt_path(path: str) -> bool:
    """Routes that may act on a read-only session."""
    if not path.startswith(API_PREFIX):
        return True
    parts = path[len(API_PREFIX):].split("/")
    if parts[0] == "auth":
        return True
    if parts[0] == "experiments":
        if parts[1:] == ["scan"]:
            return True  # opening a project is how one becomes read-only
        if len(parts) == 3 and parts[2] in ("open-folder", "close"):
            return True  # opens Explorer / lets go of the project; writes nothing
    if parts[0] == "quantification" and len(parts) == 3 and parts[1] == "statistics":
        return True  # computes statistics from the results in memory; writes nothing
    return False


def enforce_writable(session) -> None:
    """Refuse (423) if the current request would change a read-only session."""
    kind = _current_request.get()
    if kind is None or kind.exempt or kind.method in SAFE_METHODS:
        return
    if getattr(session, "read_only", False):
        raise HTTPException(STATUS, detail_for(session.locked_by))


class RequestKindMiddleware:
    """Pure ASGI: records the request's method and exemption for its handler."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = _current_request.set(
            RequestKind(scope["method"], is_exempt_path(scope["path"])))
        try:
            await self.app(scope, receive, send)
        finally:
            _current_request.reset(token)


def install_read_only_guard(app: FastAPI) -> None:
    app.add_middleware(RequestKindMiddleware)
