"""Refuse every change to a project that is open read-only.

A session opens read-only when another engine holds its output folder or the
folder cannot be written. Rather than a hand-kept list of mutating routes, any
request that is not GET/HEAD/OPTIONS and names a read-only session is refused
with 423. The session is found wherever a route takes it: any path segment
(``/masks/{session_id}/...``, ``/export/csv/{session_id}``,
``/training/data/{session_id}/collect``), a ``session_id`` query parameter, or
a ``session_id`` field in a JSON body (the ``/run`` endpoints).
WebSockets are reads and pass through.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs

from fastapi import FastAPI

API_PREFIX = "/api/v1/"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
STATUS = 423


def detail_for(locked_by: str | None) -> str:
    """The refusal text. The frontend shows it as is."""
    if locked_by:
        return f"Project is open read-only — in use by {locked_by}"
    return "Project is open read-only — the output folder is not writable"


def _is_exempt(parts: list[str]) -> bool:
    """``parts`` is the path after ``/api/v1/`` split on '/'."""
    if parts[0] == "auth":
        return True
    if parts[0] == "experiments":
        if parts[1:] == ["scan"]:
            return True  # opening a project is how one becomes read-only
        if len(parts) == 3 and parts[2] in ("open-folder", "close"):
            return True  # opens Explorer / lets go of the project; writes nothing
    return False


def _read_only_session(candidates):
    from cellquant.api.dependencies import get_session_manager

    manager = get_session_manager()
    for sid in candidates:
        if isinstance(sid, str) and sid:
            session = manager.find_session(sid)
            if session is not None and session.read_only:
                return session
    return None


def _names_a_session(candidates) -> bool:
    from cellquant.api.dependencies import get_session_manager

    manager = get_session_manager()
    return any(manager.find_session(sid) is not None for sid in candidates if sid)


def _may_be_json(scope) -> bool:
    """FastAPI reads a body without a content type as JSON too."""
    for name, value in scope.get("headers", []):
        if name == b"content-type":
            return b"json" in value.lower()
    return True


class ReadOnlyGuard:
    """Pure ASGI so a JSON body can be inspected and then handed on intact."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in SAFE_METHODS:
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if not path.startswith(API_PREFIX):
            await self.app(scope, receive, send)
            return
        parts = path[len(API_PREFIX):].split("/")
        if _is_exempt(parts):
            await self.app(scope, receive, send)
            return

        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        candidates = parts[1:] + query.get("session_id", [])
        session = _read_only_session(candidates)

        # The body is read only when the path and query name no session at
        # all (the /run endpoints): a request on a known writable session
        # passes straight through.
        if session is None and not _names_a_session(candidates) and _may_be_json(scope):
            body, receive = await _buffer_body(receive)
            try:
                payload = json.loads(body) if body else None
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                session = _read_only_session([payload.get("session_id")])

        if session is None:
            await self.app(scope, receive, send)
            return

        body = json.dumps({"detail": detail_for(session.locked_by)}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": STATUS,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })
        await send({"type": "http.response.body", "body": body})


async def _buffer_body(receive):
    """Read the whole request body; return it and a receive that replays it."""
    chunks = []
    while True:
        message = await receive()
        if message["type"] != "http.request":
            # Client went away before sending everything: replay that too.
            async def gone():
                return message
            return b"", gone
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            break
    body = b"".join(chunks)
    replayed = False

    async def replay():
        nonlocal replayed
        if not replayed:
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return body, replay


def install_read_only_guard(app: FastAPI) -> None:
    app.add_middleware(ReadOnlyGuard)
