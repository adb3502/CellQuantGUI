"""The engine-hosted tool loop: one person's turn, step by step.

For each step: check cancel and the daily budget, call the provider, record
usage (also for a step that failed, was cancelled or timed out), then run the
tool calls in order (read tools run; proposal tools only produce cards) and
send all their results back in one user turn. At most ``MAX_STEPS`` steps and
``TURN_TIMEOUT_S`` seconds per turn. One activity-log row per turn, holding
no message text, tool input or output, or file names.

Events go to ``emit`` as dicts, which the chat endpoint streams as NDJSON:
``status``, ``text``, ``retract``, ``proposal``, ``usage``, ``done``, ``error``.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from cellquant.ai.config import AiSettings
from cellquant.ai.conversations import Conversation
from cellquant.ai.messages import ERROR_MESSAGE_KEYS, MESSAGES
from cellquant.ai.prompt import system_blocks, user_turn_text
from cellquant.ai.providers.base import (
    AssistantTurn,
    Provider,
    ProviderError,
    ProviderEvent,
    Retract,
    StepRequest,
    TextDelta,
    ToolResult,
    UserTurn,
)
from cellquant.ai.config import LIMITS
from cellquant.ai.store import add_data_use, reserve, settle, spent_and_held
from cellquant.ai.tools import ToolContext, execute, tool_specs
from cellquant.ai.tools.untrusted import wrap
from cellquant.ai.types import DataCategory, Feature, Usage
from cellquant.auth.middleware import CurrentUser

logger = logging.getLogger(__name__)

MAX_STEPS = 8
TURN_TIMEOUT_S = 240
CANCEL_GRACE_S = 5.0  # after the deadline, how long a provider may take to stop and report usage
STEP_TIMEOUT_S = 180.0
MAX_USER_TURNS = 30
MAX_MESSAGE_CHARS = 4000

STATUS_TEXT = {
    "find_control": "Looking for that control…",
    "get_channel_table": "Reading the channel table…",
    "get_current_screen": "Checking which screen is open…",
    "get_experiment_summary": "Reading the experiment…",
    "get_image_preview": "Looking at an image preview…",
    "get_recent_errors": "Reading recent errors…",
    "get_results_summary": "Reading the results…",
    "get_segmentation_overview": "Checking the segmentation…",
    "get_settings": "Reading your current settings…",
    "lookup_parameter": "Looking up the parameter notes…",
    "propose_channel_roles": "Preparing a channel set-up suggestion…",
    "propose_export": "Preparing an export button…",
    "propose_navigation": "Preparing a shortcut…",
    "propose_run": "Preparing a run button…",
    "propose_settings": "Preparing a suggestion…",
}

DETAIL_KEYS = ("provider", "model", "kb_version", "data_categories", "tools", "proposals", "input_tokens",
               "output_tokens", "cache_read", "cache_write", "outcome")

Emit = Callable[[dict], Awaitable[None]]


@dataclass
class TurnContext:
    provider: Provider
    settings: AiSettings
    user: CurrentUser
    conversation: Conversation
    tool_ctx: ToolContext
    feature: Feature


@dataclass
class TurnOutcome:
    outcome: str
    usage: Usage = field(default_factory=Usage)
    tools: list[str] = field(default_factory=list)
    proposals: int = 0
    categories: set[DataCategory] = field(default_factory=lambda: {"questions"})


def fmt_units(n: int) -> str:
    return f"{n // 1000}k" if n >= 1000 else str(n)


def error_event(code: str, message: str) -> dict:
    return {"type": "error", "code": code, "message": message}


def provider_error_message(exc: ProviderError) -> str:
    key = ERROR_MESSAGE_KEYS.get(exc.code, "internal")
    if key == "rate_limited":
        return MESSAGES[key].format(n=math.ceil(exc.retry_after) if exc.retry_after else 30)
    return MESSAGES[key]


class _Turn:
    def __init__(self, ctx: TurnContext, emit: Emit):
        self.ctx = ctx
        self.emit = emit
        self.out = TurnOutcome(outcome="error:internal")
        self.timed_out = False  # the turn's own deadline passed: report a timeout, not a cancel

    async def settle(self, reservation: str | None, usage: Usage | None) -> None:
        """Release the step's hold on the budget and record what it really used."""
        user = self.ctx.user
        used = await settle(reservation, user.id, user.username, usage)
        if usage is not None and usage != Usage():
            self.out.usage = self.out.usage + usage
            await self.emit({"type": "usage", "used_today": used, "daily_budget": self.ctx.settings.daily_budget})

    async def stopped(self) -> str:
        if self.timed_out:
            return "error:timeout"  # run_turn reports it
        return await self.done("cancelled", "cancelled")

    async def on_event(self, event: ProviderEvent) -> None:
        if isinstance(event, TextDelta):
            if event.text:
                await self.emit({"type": "text", "delta": event.text})
        elif isinstance(event, Retract):
            await self.emit({"type": "retract"})

    async def done(self, stop: str, outcome: str) -> str:
        await self.emit({"type": "done", "stop": stop})
        return outcome

    async def run_tools(self, turn: AssistantTurn) -> bool:
        """Run every call in order; all results go back in one user turn. False if cancelled."""
        conv, results = self.ctx.conversation, []
        cancelled = False
        cap = LIMITS.max_tool_calls_per_step
        for i, call in enumerate(turn.tool_calls):
            if conv.cancel.is_set():
                cancelled = True
                results.append(ToolResult(call.id, wrap("error", {"message": "stopped by the person"}),
                                          is_error=True))
                continue
            if i >= cap:
                results.append(ToolResult(call.id, wrap("error", {
                    "message": f"not run: at most {cap} tool calls per step"}), is_error=True))
                continue
            await self.emit({"type": "status", "text": STATUS_TEXT.get(call.name, "Working…")})
            result, proposal, categories = await execute(self.ctx.tool_ctx, call)
            self.out.tools.append(call.name)
            self.out.categories |= categories
            if proposal is not None:
                conv.proposals[proposal.id] = proposal
                self.out.proposals += 1
                await self.emit({"type": "proposal", "proposal": proposal.model_dump(mode="json")})
            results.append(result)
        conv.transcript.append(UserTurn(None, results))
        return not cancelled

    async def loop(self) -> str:
        ctx, conv = self.ctx, self.ctx.conversation
        system, tools = system_blocks(ctx.tool_ctx.kb), tool_specs()
        for _ in range(MAX_STEPS):
            if conv.cancel.is_set():
                return await self.stopped()
            # Hold budget for this step, checked against spent + steps running in any engine.
            reservation = await reserve(ctx.user.id, ctx.settings.daily_budget)
            if reservation is None:
                spent, held = await spent_and_held(ctx.user.id)
                await self.emit(error_event("budget", MESSAGES["budget"].format(
                    used=fmt_units(spent + held), budget=fmt_units(ctx.settings.daily_budget))))
                return "error:budget"
            req = StepRequest(system=system, tools=tools, transcript=list(conv.transcript),
                              model=ctx.settings.model, effort=ctx.settings.effort, timeout_s=STEP_TIMEOUT_S)
            usage: Usage | None = None
            failure: ProviderError | None = None
            try:
                result = await ctx.provider.step(req, self.on_event, conv.cancel)
                usage = result.usage
            except ProviderError as exc:
                failure, usage = exc, exc.usage  # failed, cancelled and timed-out steps are billed too
            finally:
                # Also when the turn is cancelled outright: the hold is released.
                await asyncio.shield(self.settle(reservation, usage))
            if failure is not None:
                if failure.code == "cancelled":
                    return await self.stopped()
                logger.warning("AI provider error %s", failure)  # the code and the reason
                await self.emit(error_event(failure.code, provider_error_message(failure)))
                return f"error:{failure.code}"
            if result.stop == "refusal":
                await self.emit(error_event("refusal", MESSAGES["refusal"]))
                return "refusal"
            conv.transcript.append(result.turn)
            if result.stop == "max_tokens":
                await self.emit({"type": "text", "delta": "\n\n" + MESSAGES["cut_short"]})
                return await self.done("max_tokens", "cut_short")
            if result.stop == "end_turn" or not result.turn.tool_calls:
                return await self.done("end_turn", "ok")
            if not await self.run_tools(result.turn):
                return await self.stopped()
        await self.emit({"type": "text", "delta": MESSAGES["step_limit"]})
        return await self.done("step_limit", "step_limit")


def _start_user_turn(conv: Conversation, text: str):
    """Append the person's turn; returns how to undo it. After a turn that
    ended on tool results (an error or a stop mid-turn), the new text joins
    that user turn, so the transcript keeps alternating."""
    start = len(conv.transcript)
    last = conv.transcript[-1] if conv.transcript else None
    if isinstance(last, UserTurn) and last.text is None:
        conv.transcript[-1] = UserTurn(text, last.tool_results)
        return start, last
    conv.transcript.append(UserTurn(text, []))
    return start, None


def _undo_turn(conv: Conversation, start: int, replaced) -> None:
    del conv.transcript[start:]
    if replaced is not None:
        conv.transcript[-1] = replaced


def _close_dangling_calls(conv: Conversation) -> None:
    """A turn stopped while tools ran: answer the open calls so the transcript stays valid."""
    last = conv.transcript[-1] if conv.transcript else None
    if isinstance(last, AssistantTurn) and last.tool_calls:
        conv.transcript.append(UserTurn(None, [
            ToolResult(c.id, wrap("error", {"message": "stopped"}), is_error=True) for c in last.tool_calls]))


async def _run_with_deadline(turn: _Turn) -> str:
    """The turn's loop, ended at ``TURN_TIMEOUT_S``. At the deadline the
    provider is asked to stop through the cancel event, like the Stop button,
    and given ``CANCEL_GRACE_S`` to return (with the usage it knows); only then
    is the loop cancelled outright."""
    task = asyncio.ensure_future(turn.loop())
    done, _ = await asyncio.wait({task}, timeout=TURN_TIMEOUT_S)
    if task in done:
        return task.result()
    turn.timed_out = True
    turn.ctx.conversation.cancel.set()
    done, _ = await asyncio.wait({task}, timeout=CANCEL_GRACE_S)
    if task not in done:
        task.cancel()
        await asyncio.wait({task}, timeout=CANCEL_GRACE_S)
    elif not task.cancelled() and task.exception() is not None:
        raise task.exception()
    return "error:timeout"


async def run_turn(ctx: TurnContext, message: str, emit: Emit) -> TurnOutcome:
    conv = ctx.conversation
    start, replaced = _start_user_turn(conv, user_turn_text(ctx.tool_ctx.app_state, ctx.feature, message))
    conv.user_turns += 1
    turn = _Turn(ctx, emit)
    try:
        turn.out.outcome = await _run_with_deadline(turn)
        if turn.out.outcome == "error:timeout":
            await emit(error_event("timeout", MESSAGES["timeout"]))
    except Exception:
        logger.exception("AI turn failed")
        turn.out.outcome = "error:internal"
        await emit(error_event("internal", MESSAGES["internal"]))
    finally:
        _close_dangling_calls(conv)
        answered = any(isinstance(t, AssistantTurn) for t in conv.transcript[start:])
        if turn.out.outcome == "refusal" or not answered:
            # Nothing usable came back: forget this turn so the person can rephrase.
            _undo_turn(conv, start, replaced)
    await _record(ctx, turn.out)
    return turn.out


async def _record(ctx: TurnContext, out: TurnOutcome) -> None:
    from cellquant.auth.database import log_activity

    user = ctx.user
    try:
        await add_data_use(user.id, user.username, out.categories)
        detail = {
            "provider": ctx.provider.id,
            "model": ctx.settings.model,
            "kb_version": ctx.tool_ctx.kb.version,
            "data_categories": sorted(out.categories),
            "tools": list(out.tools),
            "proposals": out.proposals,
            "input_tokens": out.usage.input_tokens,
            "output_tokens": out.usage.output_tokens,
            "cache_read": out.usage.cache_read,
            "cache_write": out.usage.cache_write,
            "outcome": out.outcome,
        }
        await log_activity(user.id, user.username, "ai_request", f"ai:{ctx.feature}", detail)
    except Exception:
        logger.exception("could not record the AI turn")
