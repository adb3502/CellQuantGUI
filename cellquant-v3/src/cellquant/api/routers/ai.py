"""AI assistant endpoints: knowledge base, status, consent and the administrator's settings.

Like every engine route, all of them need the per-launch token. All but
``/ai/kb/*`` (static notes shipped with the app) also need a login, and
``/ai/admin/*`` needs the admin role. No route returns the API key or any
part of it, and no route reads or writes a project session.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import ValidationError

from cellquant.ai import secrets
from cellquant.ai.config import AiSettings
from cellquant.ai.kb import load_kb
from cellquant.ai.notice import NOTICE_VERSION
from cellquant.ai.providers import provider_health
from cellquant.ai.status import compute_status
from cellquant.ai.store import load_settings, record_consent, save_settings, today, usage_for_day
from cellquant.api.schemas.ai import (
    AiAdminSettings,
    AiAdminState,
    AiStatusResponse,
    ApiKeyRequest,
    ConsentRequest,
    KbControlOut,
    KbParametersResponse,
    KbParamOut,
    KbScreenOut,
    KbScreensResponse,
    UsageRowOut,
)
from cellquant.auth import activity as act
from cellquant.auth.middleware import CurrentUser, get_current_user, require_admin

router = APIRouter(prefix="/ai", tags=["ai"])

# Fixed texts: the key route never echoes what it was sent.
_KEY_BODY_INVALID = 'Send a JSON object of the form {"api_key": "..."}.'
_KEY_FORMAT_INVALID = (
    "That is not an Anthropic API key. A key starts with sk-ant- followed by at least "
    "20 letters, digits, - or _."
)


@router.get("/kb/parameters", response_model=KbParametersResponse)
async def kb_parameters():
    """Every parameter's plain-language note, for the Explain buttons.

    Needs no login, provider or consent (the launch token still applies):
    the notes are static text shipped with the app.
    """
    kb = load_kb()
    return KbParametersResponse(version=kb.version, params=[
        KbParamOut(id=p.id, label=p.label, screen=p.screen, control=p.control, type=p.type,
                   default=p.default, choices=p.choices, range=list(p.range) if p.range else None,
                   unit=p.unit, plain=p.plain, when_to_change=p.when_to_change)
        for p in kb.params.values()
    ])


@router.get("/kb/screens", response_model=KbScreensResponse)
async def kb_screens():
    """The screens and the controls the assistant can point at."""
    kb = load_kb()
    return KbScreensResponse(
        version=kb.version,
        screens=[KbScreenOut(id=s.id, route=s.route, title=s.title, purpose=s.purpose, steps=list(s.steps))
                 for s in kb.screens.values()],
        controls=[KbControlOut(id=c.id, screen=c.screen, label=c.label, anchor=c.anchor, param_id=c.param_id)
                  for c in kb.controls.values()],
    )


@router.get("/status", response_model=AiStatusResponse)
async def status(user: CurrentUser = Depends(get_current_user)):
    return await compute_status(user)


@router.post("/consent", status_code=204)
async def consent(body: ConsentRequest, request: Request, user: CurrentUser = Depends(get_current_user)):
    if body.notice_version != NOTICE_VERSION:
        raise HTTPException(status_code=409, detail="The notice has changed; read it again.")
    # The notice the person just read is the one for the current settings.
    previews = (await load_settings()).previews_enabled
    await record_consent(user.id, NOTICE_VERSION, includes_previews=previews)
    await act.log(user, "ai_consent", "ai", {"notice_version": NOTICE_VERSION, "includes_previews": previews},
                  request)
    return Response(status_code=204)


# ── Admin ──────────────────────────────────────────────────────────


async def _admin_state() -> AiAdminState:
    settings = await load_settings()
    key = secrets.read_api_key()
    health = await provider_health()
    return AiAdminState(
        settings=AiAdminSettings(**asdict(settings)),
        key_configured=key is not None,
        key_source=key.source if key else None,
        provider=health.id,
        provider_label=health.label,
        reason=health.reason,
    )


@router.get("/admin/settings", response_model=AiAdminState)
async def get_admin_settings(_: CurrentUser = Depends(require_admin)):
    return await _admin_state()


@router.put("/admin/settings", response_model=AiAdminState)
async def put_admin_settings(
    body: AiAdminSettings, request: Request, user: CurrentUser = Depends(require_admin)
):
    await save_settings(AiSettings(**body.model_dump()))
    await act.log(user, "ai_settings", "ai", body.model_dump(), request)
    return await _admin_state()


@router.put("/admin/key", status_code=204)
async def put_admin_key(request: Request, user: CurrentUser = Depends(require_admin)):
    # Parsed by hand: FastAPI's own 422 echoes the request body, key included.
    try:
        body = ApiKeyRequest.model_validate(json.loads(await request.body()))
    except (ValueError, ValidationError):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise HTTPException(status_code=422, detail=_KEY_BODY_INVALID) from None
    try:
        secrets.write_api_key(body.api_key.get_secret_value())
    except ValueError:
        raise HTTPException(status_code=422, detail=_KEY_FORMAT_INVALID) from None
    await act.log(user, "ai_key_set", "ai", {}, request)
    return Response(status_code=204)


@router.delete("/admin/key", status_code=204)
async def delete_admin_key(request: Request, user: CurrentUser = Depends(require_admin)):
    removed = secrets.remove_api_key()
    await act.log(user, "ai_key_removed", "ai", {"file_removed": removed}, request)
    return Response(status_code=204)


@router.get("/admin/usage", response_model=list[UsageRowOut])
async def get_admin_usage(
    day: str | None = Query(default=None, description="Local date, YYYY-MM-DD; today if omitted"),
    _: CurrentUser = Depends(require_admin),
):
    if day is None:
        day = today()
    else:
        try:
            day = date.fromisoformat(day).isoformat()
        except ValueError:
            raise HTTPException(status_code=422, detail="day must be a date such as 2026-12-02") from None
    return [UsageRowOut(username=r.username, units=r.units, requests=r.requests, data_categories=r.data_categories)
            for r in await usage_for_day(day)]
