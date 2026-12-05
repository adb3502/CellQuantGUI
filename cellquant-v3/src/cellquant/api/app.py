"""FastAPI application factory."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from cellquant import __version__
from cellquant.api.dependencies import init_dependencies
from cellquant.api.launch_token import install_launch_token
from cellquant.api.read_only import install_read_only_guard
from cellquant.api.middleware import setup_middleware
from cellquant.api.routers import (
    editor,
    experiments,
    export,
    images,
    masks,
    napari,
    nellie,
    quantification,
    segmentation,
    tracking,
    video,
    sabetagal,
    training,
    ws,
)
from cellquant.api.routers import auth, admin, projects
from cellquant.api.routers import system
from cellquant.api.routers import samples


def _ai_router():
    """The assistant's router, or a stand-in that says why it is unavailable.

    The assistant is optional: an import error, a bad knowledge-base file or
    anything else raised while loading ``cellquant.ai`` must not stop the
    engine (see ``ai_unavailable``).
    """
    try:
        from cellquant.api.routers import ai
        return ai.router
    except Exception as exc:  # noqa: BLE001 - any failure: the rest of the app still starts
        from cellquant.api.routers import ai_unavailable

        ai_unavailable.log.exception("The assistant could not be loaded; it is unavailable")
        return ai_unavailable.make_router(ai_unavailable.reason_for(exc))


def _start_pyramid_prune() -> None:
    """Trim the editor's pyramid cache once, off the startup path."""
    import os
    import threading

    from cellquant.editor.pyramid import prune_pyramid_cache

    try:
        cap = int(float(os.environ.get("CELLQUANT_PYRAMID_CACHE_GB", "20")) * 1_000_000_000)
    except ValueError:
        cap = 20 * 1_000_000_000
    threading.Thread(
        target=prune_pyramid_cache, args=(cap,), daemon=True, name="pyramid-prune"
    ).start()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    from cellquant.auth.database import init_db
    await init_db()
    try:
        from cellquant.ai.store import init_ai_db
        await init_ai_db()
    except Exception:  # noqa: BLE001 - the assistant is optional; /ai/status reports it
        import logging
        logging.getLogger("cellquant.ai").exception("The assistant's tables could not be prepared")
    _start_pyramid_prune()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="CellQuant",
        version=__version__,
        description="High-throughput cell quantification and tracking for microscopy",
        lifespan=_lifespan,
    )

    # Initialize singletons
    init_dependencies()

    # Middleware. Starlette puts the last-added outermost: the read-only guard
    # goes in first so only token-holders reach it, then the gate, so CORS
    # wraps both and a 401/423 still carries CORS headers (the webview could
    # not read it otherwise). Preflights never reach the gate.
    install_read_only_guard(app)
    install_launch_token(app)
    setup_middleware(app)

    # API routers
    prefix = "/api/v1"
    app.include_router(auth.router, prefix=prefix)
    app.include_router(admin.router, prefix=prefix)
    app.include_router(projects.router, prefix=prefix)
    app.include_router(experiments.router, prefix=prefix)
    app.include_router(images.router, prefix=prefix)
    app.include_router(editor.router, prefix=prefix)
    app.include_router(segmentation.router, prefix=prefix)
    app.include_router(tracking.router, prefix=prefix)
    app.include_router(video.router, prefix=prefix)
    app.include_router(sabetagal.router, prefix=prefix)
    app.include_router(masks.router, prefix=prefix)
    app.include_router(nellie.router, prefix=prefix)
    app.include_router(quantification.router, prefix=prefix)
    app.include_router(export.router, prefix=prefix)
    app.include_router(napari.router, prefix=prefix)
    app.include_router(ws.router, prefix=prefix)
    app.include_router(training.router, prefix=prefix)
    app.include_router(system.router, prefix=prefix)
    app.include_router(_ai_router(), prefix=prefix)
    app.include_router(samples.router, prefix=prefix)

    from fastapi.responses import JSONResponse
    from cellquant.tasks.queue import SessionClosed

    @app.exception_handler(SessionClosed)
    async def _session_closed(request, exc):
        # The window moved on to another project while this request was in
        # flight; the session takes no new tasks.
        return JSONResponse(status_code=409, content={
            "detail": "This project was closed in this window; open it again"})

    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request, exc):
        # FastAPI's own answer echoes the rejected input, which cannot be encoded
        # when it is NaN or infinity (the answer then fails with a 500).
        detail = [{"loc": e.get("loc"), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    # Health check
    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": __version__}

    # Serve pre-built frontend (SPA — must be LAST, after all API routes)
    mount_frontend(app, Path(__file__).parent.parent / "static")

    return app


def mount_frontend(app: FastAPI, static_dir: Path) -> bool:
    """Serve the built SvelteKit app, if there is one.

    The build is not in git (the Docker build produces it), so a fresh
    checkout's static/ holds only .gitkeep. Mounting static/_app then
    crashed create_app(); an API-only backend must still start.
    Returns whether the frontend was mounted.
    """
    if not (static_dir / "_app").is_dir():
        return False

    from fastapi import Request as _Request
    from fastapi.responses import FileResponse

    # Mount static assets (JS/CSS/images) at /_app
    app.mount("/_app", StaticFiles(directory=str(static_dir / "_app")), name="assets")

    # SPA catch-all: serve index.html for any unmatched path
    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str, request: _Request):
        index = static_dir / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"detail": "Frontend not built"}

    return True
