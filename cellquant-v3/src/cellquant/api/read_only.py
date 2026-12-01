"""Refuse every change to a project that is open read-only.

A session opens read-only when another engine holds its output folder or the
folder cannot be written. Rather than a hand-kept list of mutating routes, any
request that is not GET/HEAD/OPTIONS and names a read-only session is refused
with 423. The session is found wherever a route takes it: any path segment
(``/masks/{session_id}/...``, ``/export/csv/{session_id}``,
``/training/data/{session_id}/collect``), a ``session_id`` query parameter, or
a ``session_id`` field in a JSON body (the ``/run`` endpoints). All of them
are checked: any one naming a read-only session gets the 423. Only bodies
that are, or may be, JSON are read, up to ``MAX_JSON_BODY``; uploads such as
mask TIFFs stream through untouched. WebSockets are reads and pass through.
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


# Largest body the guard reads to look for a ``session_id``. Every JSON body
# a route takes is far smaller; anything bigger that claims (or looks) to be
# JSON is refused rather than passed on uninspected.
MAX_JSON_BODY = 16 * 1024 * 1024
TOO_LARGE = 413
_WHITESPACE = b" \t\r\n"


def _content_type(scope) -> bytes | None:
    for name, value in scope.get("headers", []):
        if name == b"content-type":
            return value.lower()
    return None


async def _send_json(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    })
    await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(Exception):
    pass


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
        session = _read_only_session(parts[1:] + query.get("session_id", []))

        # Every candidate counts: a JSON body naming a read-only session is
        # refused even when the path or query names a writable one.
        if session is None:
            ctype = _content_type(scope)
            if ctype is None or b"json" in ctype:
                # FastAPI parses a body without a content type as JSON too;
                # only one that starts like a JSON object can carry an id.
                try:
                    body, receive = await _read_json_body(receive, sniff=ctype is None)
                except _BodyTooLarge:
                    await _send_json(send, TOO_LARGE, "Request body too large")
                    return
                if body is not None:
                    try:
                        payload = json.loads(body) if body else None
                    except ValueError:
                        payload = None
                    if isinstance(payload, dict):
                        session = _read_only_session([payload.get("session_id")])

        if session is None:
            await self.app(scope, receive, send)
            return
        await _send_json(send, STATUS, detail_for(session.locked_by))


async def _read_json_body(receive, sniff: bool):
    """Read a JSON body for inspection; return it and a receive replaying it.

    With ``sniff`` (no content type) reading stops at the first byte that is
    not whitespace unless it is ``{``: such a body (e.g. a TIFF) cannot be a
    JSON object, is returned as None and streams on to the route untouched.
    Raises ``_BodyTooLarge`` past ``MAX_JSON_BODY``.
    """
    held = []          # messages read so far, replayed in order
    size = 0
    looks_json = not sniff
    while True:
        message = await receive()
        held.append(message)
        if message["type"] != "http.request":
            break  # client went away; replay that as well
        chunk = message.get("body", b"")
        size += len(chunk)
        if not looks_json:
            stripped = chunk.lstrip(_WHITESPACE)
            if stripped:
                if stripped[:1] != b"{":
                    return None, _replay(held, receive)
                looks_json = True
        if size > MAX_JSON_BODY:
            raise _BodyTooLarge()
        if not message.get("more_body", False):
            break
    body = b"".join(m.get("body", b"") for m in held if m["type"] == "http.request")
    if not looks_json:
        body = b""  # all whitespace (or empty)
    return body, _replay(held, receive)


def _replay(held, receive):
    """A receive that hands back ``held`` in order, then reads on."""
    pending = list(held)

    async def replay():
        if pending:
            return pending.pop(0)
        return await receive()

    return replay


def install_read_only_guard(app: FastAPI) -> None:
    app.add_middleware(ReadOnlyGuard)
