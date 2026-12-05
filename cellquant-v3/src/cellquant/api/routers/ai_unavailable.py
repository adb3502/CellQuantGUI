"""The assistant's stand-in when ``cellquant.ai`` cannot be loaded.

The assistant is optional. A missing or malformed knowledge-base file, a
broken import or an assistant database that cannot be opened must not stop
the engine: everything else keeps working, and ``GET /ai/status`` says the
assistant is unavailable and why, in plain words. This module imports
nothing from ``cellquant.ai``.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from cellquant.api.schemas.ai import AiStatusResponse, NoticeOut
from cellquant.auth.middleware import CurrentUser, get_current_user

log = logging.getLogger("cellquant.ai")

PLAIN_REASON = ("The assistant could not be loaded ({detail}). "
                "The rest of CellQuant works; reinstalling CellQuant usually fixes this.")


def reason_for(exc: BaseException) -> str:
    """A short, plain reason: the kind of failure, never a traceback or a path."""
    kind = {
        "ModuleNotFoundError": "a part of the assistant is missing",
        "ImportError": "a part of the assistant is missing",
        "FileNotFoundError": "a knowledge-base file is missing",
        "OperationalError": "its database could not be opened",
        "DatabaseError": "its database could not be opened",
    }.get(type(exc).__name__, "its files could not be read")
    return PLAIN_REASON.format(detail=kind)


def unavailable_status(reason: str) -> AiStatusResponse:
    return AiStatusResponse(
        available=False, enabled=False, provider=None, provider_label=None, reason=reason,
        consent_required=False, notice_version=0,
        notice=NoticeOut(title="", body="", categories=[]),
        previews_enabled=False, used_today=0, daily_budget=0, kb_version=None)


def make_router(reason: str) -> APIRouter:
    """``/ai/status`` says unavailable; every other ``/ai`` path answers 503."""
    router = APIRouter(prefix="/ai", tags=["ai"])

    @router.get("/status", response_model=AiStatusResponse)
    async def status(user: CurrentUser = Depends(get_current_user)):
        return unavailable_status(reason)

    @router.api_route("/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False)
    async def other(rest: str, user: CurrentUser = Depends(get_current_user)):
        raise HTTPException(status_code=503, detail=reason)

    return router
