"""Per-launch token gate.

The desktop app starts the engine with a random token in
``CELLQUANT_LAUNCH_TOKEN`` and attaches it to every request, so another
Windows session on the same machine cannot call someone else's engine.
With the variable unset (development, tests) the gate is off.

Before the app sends the token anywhere it asks ``GET /api/launch-check?nonce=<hex>``
and expects HMAC-SHA256(token, nonce) back: proof that whatever listens on the
port holds the token, without the token crossing the wire to an unverified listener.
"""

import hashlib
import hmac
import json
import logging
import os
import re
from urllib.parse import parse_qs

from fastapi import FastAPI

TOKEN_ENV = "CELLQUANT_LAUNCH_TOKEN"
HEADER_NAME = b"x-cellquant-launch"
QUERY_PARAM = "lt"
COOKIE_NAME = "cq_lt"
WS_CLOSE_CODE = 4401
HEALTH_PATH = "/api/health"
CHECK_PATH = "/api/launch-check"
_NONCE = re.compile(r"[0-9a-f]{64}")

_REJECTION = json.dumps({"detail": "launch token required"}).encode()


def _cookie_values(cookie_header: str, name: str) -> list[str]:
    """Values of cookie ``name``, tolerant of malformed siblings.

    ``http.cookies.SimpleCookie`` abandons the rest of the header at the first
    cookie it cannot parse, and other apps share the host's cookie jar.
    """
    values = []
    for part in cookie_header.split(";"):
        key, sep, value = part.partition("=")
        if sep and key.strip() == name:
            values.append(value.strip().strip('"'))
    return values


def _presented_tokens(scope) -> list[str]:
    """Every token the request carries, from header, query and cookie."""
    found: list[str] = []
    for name, value in scope.get("headers", []):
        if name == HEADER_NAME:
            found.append(value.decode("latin-1"))
        elif name == b"cookie":
            found.extend(_cookie_values(value.decode("latin-1"), COOKIE_NAME))
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    found.extend(query.get(QUERY_PARAM, []))
    return found


_LT_PARAM = re.compile(r'([?&]' + QUERY_PARAM + r'=)[^&#\s"]*')


class _RedactTokenFilter(logging.Filter):
    """Keep the launch token out of uvicorn's access log.

    The token rides in the URL for WebSockets and media, and the log may be
    readable by other Windows users.
    """

    def __init__(self, token: str):
        super().__init__()
        self._token = token

    def _clean(self, value):
        if not isinstance(value, str):
            return value
        value = _LT_PARAM.sub(r"\g<1>***", value)
        return value.replace(self._token, "***")

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._clean(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._clean(a) for a in record.args)
        return True


def launch_gate_active() -> bool:
    """True when this engine was started with a launch token (by the desktop app)."""
    return bool(os.environ.get(TOKEN_ENV))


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

    def _proof(self, scope) -> bytes | None:
        """The answer to a launch check, or None when its nonce is not 64 lower-case hex."""
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        nonces = query.get("nonce", [])
        if len(nonces) != 1 or not _NONCE.fullmatch(nonces[0]):
            return None
        proof = hmac.new(self._token, nonces[0].encode(), hashlib.sha256).hexdigest()
        return json.dumps({"proof": proof}).encode()

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] == "http"
            and scope["method"] == "GET"
            and scope["path"] == CHECK_PATH
        ):
            body = self._proof(scope)
            status = 200 if body is not None else 400
            body = body if body is not None else b'{"detail": "nonce must be 64 hex characters"}'
            await send({
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"cache-control", b"no-store"),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return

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
    # uvicorn.access logs HTTP requests; uvicorn.error logs WebSocket handshakes.
    for name in ("uvicorn.access", "uvicorn.error"):
        log = logging.getLogger(name)
        mine = [f for f in log.filters if isinstance(f, _RedactTokenFilter)]
        if mine:
            # One filter per logger, holding the token this app was given (an
            # app made later in the same process may have another).
            mine[0]._token = token
        else:
            log.addFilter(_RedactTokenFilter(token))
    app.add_middleware(LaunchTokenMiddleware, token=token)
