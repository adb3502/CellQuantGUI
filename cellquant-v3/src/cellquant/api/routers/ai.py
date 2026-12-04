"""AI assistant endpoints: knowledge base, status, consent and the administrator's settings.

Like every engine route, all of them need the per-launch token. All but
``/ai/kb/*`` (static notes shipped with the app) also need a login, and
``/ai/admin/*`` needs the admin role. No route returns the API key or any
part of it. Chat only reads a project session; applying a proposal is
checked like any other change (423 on a read-only project).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from cellquant.ai import secrets
from cellquant.ai.config import AiSettings
from cellquant.ai.conversations import STORE, Conversation, ConversationBusy
from cellquant.ai.kb import KbValueError, load_kb, validate_value
from cellquant.ai.loop import MAX_USER_TURNS, TurnContext, error_event, fmt_units, run_turn
from cellquant.ai.messages import MESSAGES
from cellquant.ai.notice import NOTICE_VERSION, notice_text
from cellquant.ai.providers import get_provider, provider_health
from cellquant.ai.status import compute_status
from cellquant.ai.store import (
    has_consent,
    load_settings,
    record_consent,
    save_settings,
    spent_and_held,
    today,
    usage_for_day,
)
from cellquant.ai.tools import ToolContext
from cellquant.api.dependencies import get_session_manager, get_task_queue
from cellquant.api.read_only import enforce_writable
from cellquant.api.schemas.ai import (
    AiAdminSettings,
    AiAdminState,
    AiStatusResponse,
    ApiKeyRequest,
    ChatRequest,
    ConsentRequest,
    KbControlOut,
    KbParametersResponse,
    KbParamOut,
    KbScreenOut,
    KbScreensResponse,
    ProposalApplyRequest,
    ProposalOutcomeRequest,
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
    try:
        return await compute_status(user)
    except Exception as exc:  # noqa: BLE001 - e.g. the assistant's database: say so, plainly
        from cellquant.api.routers import ai_unavailable

        ai_unavailable.log.exception("The assistant's status could not be read")
        return ai_unavailable.unavailable_status(ai_unavailable.reason_for(exc))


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


# ── Chat ───────────────────────────────────────────────────────────
#
# Chat reads the open experiment but never changes it, so it works on a
# read-only session: the session is looked up directly, not through
# api.dependencies.get_session (whose 423 guard is for changes). Applying a
# proposal is a change and goes through the same guard as doing it by hand.


def _gate_code(reason: str) -> str:
    for key, text in MESSAGES.items():
        if text == reason:
            return key
    return "no_provider"


async def _gates(user: CurrentUser, settings: AiSettings, conv: Conversation | None):
    """The first gate (spec §8.1 order) that refuses this turn, as an error event; None if all pass."""
    if not settings.enabled:
        return error_event("disabled", MESSAGES["disabled"]), None
    provider = get_provider()
    if provider is None:
        health = await provider_health()
        return error_event("no_provider", health.reason or MESSAGES["no_provider"]), None
    reason = await provider.health()
    if reason is not None:
        return error_event(_gate_code(reason), reason), None
    if not await has_consent(user.id, NOTICE_VERSION, needs_previews=settings.previews_enabled):
        notice = notice_text(settings.previews_enabled, provider.id)
        return error_event("consent_required", notice.body), None
    spent, held = await spent_and_held(user.id)  # held: steps running now in any engine
    used = spent + held
    if used >= settings.daily_budget:
        return error_event("budget", MESSAGES["budget"].format(
            used=fmt_units(used), budget=fmt_units(settings.daily_budget))), None
    if conv is not None and conv.user_turns >= MAX_USER_TURNS:
        return error_event("conversation_full", MESSAGES["conversation_full"]), None
    return None, provider


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


_BUSY_SAME = "The assistant is still answering in this conversation."
_BUSY_OTHER = ("The assistant is already answering one of your questions. Wait for it to finish, "
               "or stop it, then ask again.")


@router.post("/chat")
async def chat(body: ChatRequest, request: Request, user: CurrentUser = Depends(get_current_user)):
    session = None
    if body.session_id is not None:
        session = get_session_manager().get_session(body.session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="That experiment is not open.")
    # Claim the conversation before anything awaits: a second request for it
    # (another window, a double click) cannot slip in between check and claim.
    try:
        claimed = STORE.claim(user.id, body.conversation_id)
    except ConversationBusy as exc:
        if exc.same:
            raise HTTPException(status_code=409, detail=_BUSY_SAME) from None
        raise HTTPException(status_code=429, detail=_BUSY_OTHER) from None
    if claimed is None:  # unknown, someone else's, or cleared by a restart
        raise HTTPException(status_code=404, detail=MESSAGES["restarted"])
    conv, created = claimed
    started = False
    try:
        settings = await load_settings()
        refusal, provider = await _gates(user, settings, conv)
        if refusal is not None:
            return StreamingResponse(iter([_line(refusal)]), media_type="application/x-ndjson")
        # One person at a time per engine: someone else's conversations go
        # (only once this person's request has passed the gates).
        STORE.drop_all_except(user.id)
        STORE.prune_idle()
        tool_ctx = ToolContext(
            session=session, ui=body.ui, app_state=body.app_state, settings=settings, caps=provider.caps,
            kb=load_kb(), queue=get_task_queue(),
            previews_consented=await has_consent(user.id, NOTICE_VERSION, needs_previews=True),
        )
        turn = TurnContext(provider, settings, user, conv, tool_ctx, body.feature)
        events: asyncio.Queue = asyncio.Queue()

        async def runner():
            try:
                await run_turn(turn, body.message, events.put)
            finally:
                STORE.release(conv)
                await events.put(None)

        task = asyncio.create_task(runner())
        started = True
    finally:
        if not started:
            STORE.release(conv, forget=created)  # refused or failed before the turn began

    async def stream():
        try:
            yield _line({"type": "start", "conversation_id": conv.id})
            while True:
                try:
                    event = await asyncio.wait_for(events.get(), 0.5)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        conv.cancel.set()  # the window went away: stop spending
                    continue
                if event is None:
                    break
                yield _line(event)
        finally:
            if not task.done():
                conv.cancel.set()

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@router.post("/chat/{conversation_id}/cancel", status_code=204)
async def cancel_chat(conversation_id: str, user: CurrentUser = Depends(get_current_user)):
    conv = STORE.get(user.id, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=MESSAGES["restarted"])
    conv.cancel.set()
    return Response(status_code=204)


@router.delete("/chat/{conversation_id}", status_code=204)
async def delete_chat(conversation_id: str, user: CurrentUser = Depends(get_current_user)):
    if not STORE.drop(user.id, conversation_id):
        raise HTTPException(status_code=404, detail=MESSAGES["restarted"])
    return Response(status_code=204)


# ── Proposals ──────────────────────────────────────────────────────


def _find_proposal(user: CurrentUser, proposal_id: str):
    found = STORE.find_proposal(user.id, proposal_id)
    if found is None:
        raise HTTPException(status_code=404, detail="That suggestion is no longer available.")
    return found


def same_value(a, b) -> bool:
    """Equal in type and value (review batch B, Minor 6): ``True`` is not ``1``,
    ``1`` and ``1.0`` are the same number, a list equals the same tuple."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _proposal_detail(proposal, outcome: str) -> dict:
    return {"kind": proposal.kind, "param_ids": [c.param_id for c in proposal.changes or []], "outcome": outcome}


async def _apply_roles(proposal, body: ProposalApplyRequest, session, kb, user, request):
    """The channel-role check: every row valid again for the experiment as it is now,
    and the page's channel table unchanged since the suggestion."""
    if session is None:
        raise HTTPException(status_code=409, detail=MESSAGES["other_experiment"])
    from cellquant.ai.config import AiSettings
    from cellquant.ai.providers.fake import ALL_CAPS
    from cellquant.ai.tools import ToolError
    from cellquant.ai.tools.proposals import ROLE_FIELDS, build_role_rows
    from cellquant.api.schemas.ai import AppState, UiSnapshot

    ctx = ToolContext(session=session, ui=UiSnapshot(channel_roles=body.current_roles or []), app_state=AppState(),
                      settings=AiSettings(), caps=ALL_CAPS, kb=kb, queue=None)
    stored = proposal.channel_roles or ()
    rows = [{"suffix": r.suffix, **{f: getattr(r.to, key) for f, (key, _) in ROLE_FIELDS.items()}} for r in stored]
    try:
        now = build_role_rows(ctx, rows)
    except ToolError as exc:
        status = 409 if "experiment" in str(exc) or "missing" in str(exc) else 422
        detail = MESSAGES["other_experiment"] if status == 409 else str(exc)
        raise HTTPException(status_code=status, detail=detail) from None
    stale = [n["suffix"] for n, s in zip(now, stored)
             if not all(same_value(n["from"].get(k), getattr(s.from_, k)) for k in n["from"])]
    if stale and not body.force:
        await act.log(user, "ai_proposal", "ai:channel_roles", _proposal_detail(proposal, "stale"), request)
        return JSONResponse(status_code=409, content={"detail": MESSAGES["stale"], "stale": stale})
    await act.log(user, "ai_proposal", "ai:channel_roles", _proposal_detail(proposal, "checked"), request)
    return {"status": "ok", "channel_roles": [r.model_dump(mode="json") for r in stored]}


async def _apply_action(proposal, session, user, request):
    """A run or export, checked again against the experiment as it is now: the
    page then presses its own button (with its own confirmations)."""
    import anyio

    from cellquant.ai.tools import ToolError
    from cellquant.ai.tools.proposals import check_export, check_run

    if session is None:
        raise HTTPException(status_code=409, detail=MESSAGES["other_experiment"])
    try:
        if proposal.kind == "run":
            spec = await anyio.to_thread.run_sync(check_run, session, proposal.run.action, get_task_queue())
        else:
            spec = await anyio.to_thread.run_sync(check_export, session, proposal.export.format)
    except ToolError as exc:
        await act.log(user, "ai_proposal", f"ai:{proposal.kind}", _proposal_detail(proposal, "stale"), request)
        raise HTTPException(status_code=409, detail=str(exc)) from None
    await act.log(user, "ai_proposal", f"ai:{proposal.kind}", _proposal_detail(proposal, "checked"), request)
    return {"status": "ok", proposal.kind: spec.model_dump(mode="json")}


@router.post("/proposals/{proposal_id}/outcome", status_code=204)
async def proposal_outcome(proposal_id: str, body: ProposalOutcomeRequest, request: Request,
                           user: CurrentUser = Depends(get_current_user)):
    _, proposal = _find_proposal(user, proposal_id)
    await act.log(user, "ai_proposal", f"ai:{proposal.kind}", _proposal_detail(proposal, body.outcome), request)
    return Response(status_code=204)


@router.post("/proposals/{proposal_id}/apply")
async def apply_proposal(proposal_id: str, body: ProposalApplyRequest, request: Request,
                         user: CurrentUser = Depends(get_current_user)):
    """Check a proposal just before the page applies it.

    Same permissions as changing the settings by hand: a read-only project is
    refused (423) exactly like every other change. The suggestion must belong
    to the experiment that is open now, every value is validated again, and
    if the page's current values differ from those the suggestion was made
    against, it is refused as stale (409) unless the person confirmed.
    """
    session = None
    if body.session_id is not None:
        session = get_session_manager().get_session(body.session_id)
        if session is None:
            raise HTTPException(status_code=409, detail=MESSAGES["other_experiment"])
        enforce_writable(session)  # 423 on a read-only project, like doing it by hand
    _, proposal = _find_proposal(user, proposal_id)
    if proposal.kind not in ("settings", "channel_roles", "run", "export"):
        raise HTTPException(status_code=422, detail="Only settings, channel, run and export suggestions are "
                                                    "applied this way.")
    if proposal.session_id != body.session_id:
        raise HTTPException(status_code=409, detail=MESSAGES["other_experiment"])
    if proposal.kind in ("run", "export"):
        return await _apply_action(proposal, session, user, request)
    kb = load_kb()
    if proposal.kind == "channel_roles":
        return await _apply_roles(proposal, body, session, kb, user, request)
    current = {(c.param_id, c.condition): c.value for c in body.current}
    stale = []
    for change in proposal.changes or []:
        try:
            validate_value(kb, change.param_id, change.to_value)
        except KbValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if change.condition is not None and (session is None or change.condition not in session.conditions):
            raise HTTPException(status_code=409, detail=MESSAGES["other_experiment"])
        key = (change.param_id, change.condition)
        if key not in current or not same_value(current[key], change.from_value):
            stale.append(change.param_id)
    if stale and not body.force:
        await act.log(user, "ai_proposal", "ai:settings", _proposal_detail(proposal, "stale"), request)
        return JSONResponse(status_code=409, content={"detail": MESSAGES["stale"], "stale": stale})
    # The page applies the change and reports the real outcome to /outcome.
    await act.log(user, "ai_proposal", "ai:settings", _proposal_detail(proposal, "checked"), request)
    return {"status": "ok", "changes": [c.model_dump(mode="json") for c in proposal.changes or []]}
