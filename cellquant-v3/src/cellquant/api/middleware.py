"""FastAPI middleware for CORS and error handling."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


ALLOWED_ORIGINS = [
    "http://tauri.localhost",
    "tauri://localhost",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


# Response headers the frontend reads cross-origin (CORS hides all but the
# safelisted ones otherwise): X-Vmin/X-Vmax on the heatmap images, and the
# download file name on the export and video-results routes.
EXPOSED_HEADERS = ["X-Vmin", "X-Vmax", "Content-Disposition"]


class VaryOnOrigin:
    """Every HTTP answer says ``Vary: Origin``.

    CORSMiddleware adds it only when the request has an Origin header. An
    ``<img>`` load (no Origin) of a cacheable answer (the Video page's frames:
    ``Cache-Control: private, max-age=3600``) is then stored without CORS
    headers and without Vary, and the page's later ``fetch()`` of the same URL
    (with CORS) is served that copy and fails. With ``Vary: Origin`` the cache
    keeps the two apart.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_varying(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                vary = [v for k, v in headers if k.lower() == b"vary"]
                tokens = {t.strip().lower() for v in vary for t in v.split(b",")}
                if b"origin" not in tokens and b"*" not in tokens:
                    headers = [(k, v) for k, v in headers if k.lower() != b"vary"]
                    joined = b", ".join([*(v for v in vary if v.strip()), b"Origin"])
                    headers.append((b"vary", joined))
                    message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_varying)


def setup_middleware(app: FastAPI):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=EXPOSED_HEADERS,
    )
    # Outside CORS (added last, so outermost): it sees the "Vary: Origin" CORS
    # adds for a request with an Origin, and never adds a second one.
    app.add_middleware(VaryOnOrigin)
