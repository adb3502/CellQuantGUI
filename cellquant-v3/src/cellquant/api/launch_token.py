"""Per-launch token gate.

The desktop app starts the engine with a random token in
``CELLQUANT_LAUNCH_TOKEN`` and attaches it to every request, so another
Windows session on the same machine cannot call someone else's engine.
With the variable unset (development, tests) the gate is off.
"""

import hmac
import json
import os
from http.cookies import SimpleCookie
from urllib.parse import parse_qs

from fastapi import FastAPI

TOKEN_ENV = "CELLQUANT_LAUNCH_TOKEN"
HEADER_NAME = b"x-cellquant-launch"
QUERY_PARAM = "lt"
COOKIE_NAME = "cq_lt"
WS_CLOSE_CODE = 4401
HEALTH_PATH = "/api/health"

_REJECTION = json.dumps({"detail": "launch token required"}).encode()


def _presented_tokens(scope) -> list[str]:
    """Every token the request carries, from header, query and cookie."""
    found: list[str] = []
    cookie_header = None
    for name, value in scope.get("headers", []):
        if name == HEADER_NAME:
            found.append(value.decode("latin-1"))
        elif name == b"cookie":
            cookie_header = value.decode("latin-1")
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    found.extend(query.get(QUERY_PARAM, []))
    if cookie_header:
        jar = SimpleCookie()
        try:
            jar.load(cookie_header)
        except Exception:
            pass
        if COOKIE_NAME in jar:
            found.append(jar[COOKIE_NAME].value)
    return found


class LaunchTokenMiddleware:
    """Pure ASGI so that WebSocket handshakes are gated as well as HTTP."""

    def __init__(self, app, token: str):
        self.app = app
        self._token = token.encode()

    def _allowed(self, scope) -> bool:
        if scope["type"] == "http":
            if scope["method"] == "OPTIONS":
                return True
            if scope["method"] == "GET" and scope["path"] == HEALTH_PATH:
                return True
        return any(
            hmac.compare_digest(self._token, t.encode()) for t in _presented_tokens(scope)
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or self._allowed(scope):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            # Consume the connect event, then refuse the handshake.
            await receive()
            await send({"type": "websocket.close", "code": WS_CLOSE_CODE})
            return

        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(_REJECTION)).encode()),
            ],
        })
        await send({"type": "http.response.body", "body": _REJECTION})


def install_launch_token(app: FastAPI) -> None:
    """Gate ``app`` on ``CELLQUANT_LAUNCH_TOKEN``; no-op when it is unset."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        return
    app.add_middleware(LaunchTokenMiddleware, token=token)
