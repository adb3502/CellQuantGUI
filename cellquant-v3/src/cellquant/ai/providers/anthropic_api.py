"""Production provider: the Anthropic Messages API through the official ``anthropic`` SDK.

Imported only when this provider is selected (``providers._build``), so the
engine starts without the package. Request shape (spec §7.2, plan Global
Constraints), following the claude-api skill:

* ``client.beta.messages.stream(...)`` and ``get_final_message()``;
* model from the admin settings (default ``claude-opus-5-5``),
  ``thinking={"type": "adaptive"}``, ``output_config={"effort": ...}``,
  ``max_tokens=16000``;
* refusals fall back server-side: ``betas=["server-side-fallback-2026-07-01"]``,
  ``fallbacks="default"``; ``stop_reason`` is checked before content is used;
* caching: the knowledge-base system block carries
  ``cache_control={"type": "ephemeral", "ttl": "1h"}`` and the request a
  top-level ``cache_control={"type": "ephemeral"}`` for the conversation tail;
* every tool is ``strict: true`` with ``eager_input_streaming: true``; no
  forced ``tool_choice``; every tool input is validated by the engine anyway;
* the key is read **at every call** (``secrets.read_api_key``: the key the
  administrator stored, or the documented ``ANTHROPIC_API_KEY`` override) and
  always passed explicitly, so a replaced key works at once and the SDK never
  falls back to another credential on the machine (``ANTHROPIC_AUTH_TOKEN``,
  profiles, workload identity);
* requests go to ``https://api.anthropic.com`` only: the base URL is passed
  explicitly, so ``ANTHROPIC_BASE_URL`` cannot redirect the key and the
  prompts, and every header named in ``ANTHROPIC_CUSTOM_HEADERS`` (which the
  SDK always merges) is cancelled; the SDK's own loggers are held at WARNING,
  so ``ANTHROPIC_LOG=debug`` cannot write request bodies to the engine log;
* typed SDK errors map to ``ProviderError`` codes, most specific first, with
  the usage seen so far; so does anything else the stream raises (a broken
  connection mid-stream is ``unavailable``), so no step ends unbilled;
* eager input streaming leaves tool inputs unvalidated by the API (skill,
  "Eager input streaming"): each tool input is parsed **strictly** from the
  streamed text, and a call whose input is not one JSON object comes back
  with ``invalid_json`` set, so the engine answers it with an
  ``INVALID_JSON`` error result instead of running it (the engine then
  validates every parsed input against the tool's model). When the SDK's
  tolerant parser cannot even follow the stream it raises ``ValueError``
  before the block is complete: there is no ``tool_use_id`` to answer, so
  the request is re-issued once (the text of the failed attempt retracted,
  both attempts billed), then the step fails as ``bad_request``;
* ``stop_reason`` is checked before any tool call is returned: nothing from
  a ``refusal`` or a cut-off (``max_tokens``) reply ever runs.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from dataclasses import replace
from typing import Any

import anthropic
import httpx2  # the SDK's HTTP library (installed with it)

from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers.base import (
    AssistantTurn,
    EventSink,
    ProviderCaps,
    ProviderError,
    Retract,
    StepRequest,
    StepResult,
    TextDelta,
    ToolCall,
    UserTurn,
    parse_tool_input,
)
from cellquant.ai.secrets import read_api_key
from cellquant.ai.types import Usage

logger = logging.getLogger(__name__)

LABEL = "Anthropic API"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CLIENT_TIMEOUT = anthropic.Timeout(120.0, connect=10.0)
API_BASE_URL = "https://api.anthropic.com"
_SDK_LOGGERS = ("anthropic", "httpx2", "httpcore2")

# JSON-schema keywords strict tool use does not accept (claude-api skill, JSON Schema Limitations).
_UNSUPPORTED = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
                "maxLength", "minItems", "maxItems", "uniqueItems", "pattern", "title", "default"}
# Keywords whose value maps names to schemas.
_SCHEMA_MAPS = {"properties", "$defs", "definitions"}
# An untyped value ("any JSON") stated as the types the engine accepts.
_ANY_VALUE = {"anyOf": [{"type": "number"}, {"type": "string"}, {"type": "boolean"}, {"type": "null"},
                        {"type": "array", "items": {"type": "string"}}]}


def strict_schema(schema: Any) -> Any:
    """``schema`` in the subset strict tool use accepts: every object closed,
    no numeric/length constraints (the engine checks those itself)."""
    if isinstance(schema, list):
        return [strict_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    if schema == {}:
        return copy.deepcopy(_ANY_VALUE)
    out = {}
    for k, v in schema.items():
        if k in _UNSUPPORTED:
            continue
        if k in _SCHEMA_MAPS and isinstance(v, dict):
            # A map of names to schemas, not a schema: its keys are the tool's own
            # names (never keywords), and an empty map means "none", not "any value".
            out[k] = {name: strict_schema(sub) for name, sub in v.items()}
        else:
            out[k] = strict_schema(v)
    if not out:  # only annotations (a pydantic ``Any`` field is {"title": ..., "default": ...})
        return copy.deepcopy(_ANY_VALUE)
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        out.setdefault("properties", {})
        out.setdefault("required", [])
    return out


# ── Request ────────────────────────────────────────────────────────


def _tool_result_block(r) -> dict:
    content: list[dict] = [{"type": "text", "text": r.content}]
    for img in r.images:
        content.append({"type": "image", "source": {"type": "base64", "media_type": img.media_type,
                                                    "data": img.data_b64}})
    block = {"type": "tool_result", "tool_use_id": r.call_id, "content": content}
    if r.is_error:
        block["is_error"] = True
    return block


def to_messages(transcript) -> list[dict]:
    """The engine's transcript as Messages API messages. Assistant turns are
    resent exactly as the API returned them (``raw``), as preserved thinking
    requires; tool results come before the person's text in a user turn."""
    messages: list[dict] = []
    for turn in transcript:
        if isinstance(turn, UserTurn):
            blocks = [_tool_result_block(r) for r in turn.tool_results]
            if turn.text is not None:
                blocks.append({"type": "text", "text": turn.text})
            if blocks:
                messages.append({"role": "user", "content": blocks})
        else:
            if turn.raw is not None:
                content = echo_content(turn.raw)
            else:
                content = ([{"type": "text", "text": turn.text}] if turn.text else []) + [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in turn.tool_calls]
            if content:  # an empty assistant message is rejected by the API
                messages.append({"role": "assistant", "content": content})
    return messages


_MODEL_INTERNAL_BEFORE_FALLBACK = {"thinking", "redacted_thinking", "tool_use"}


def _block_type(block) -> str:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", "")


def echo_content(content: list) -> list:
    """Content to send back for an assistant turn (skill: echoing fallback turns).

    After a mid-output fallback, blocks before the final ``fallback`` block that
    are thinking, redacted thinking, tool use, an unpaired server tool use or
    an unknown internal type are left out; text, paired server-tool blocks and
    everything from the ``fallback`` block on are echoed unchanged, in place."""
    last = max((i for i, b in enumerate(content) if _block_type(b) == "fallback"), default=-1)
    if last < 0:
        return list(content)
    known = {"text", "fallback", "server_tool_use", "web_search_tool_result", "web_fetch_tool_result"}
    before = content[:last]
    result_ids = {getattr(b, "tool_use_id", None) if not isinstance(b, dict) else b.get("tool_use_id")
                  for b in before}
    kept = []
    for b in before:
        t = _block_type(b)
        if t in _MODEL_INTERNAL_BEFORE_FALLBACK:
            continue
        if t == "server_tool_use":
            bid = b.get("id") if isinstance(b, dict) else getattr(b, "id", None)
            if bid not in result_ids:
                continue
        elif t not in known and not t.endswith("_tool_result"):
            continue
        kept.append(b)
    return kept + list(content[last:])


def build_params(req: StepRequest) -> dict:
    system = []
    for b in req.system:
        block = {"type": "text", "text": b.text}
        if b.cache_ttl:
            block["cache_control"] = {"type": "ephemeral", "ttl": b.cache_ttl}
        system.append(block)
    tools = [{"name": t.name, "description": t.description, "input_schema": strict_schema(t.input_schema),
              "strict": True, "eager_input_streaming": True} for t in req.tools]
    return {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": req.effort},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "cache_control": {"type": "ephemeral"},
        "system": system,
        "tools": tools,
        "messages": to_messages(req.transcript),
    }


# ── Response ───────────────────────────────────────────────────────


def _usage_of(u) -> Usage:
    def n(name):
        v = getattr(u, name, None) if not isinstance(u, dict) else u.get(name)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

    return Usage(n("input_tokens"), n("output_tokens"), n("cache_read_input_tokens"),
                 n("cache_creation_input_tokens"))


def message_usage(msg) -> Usage:
    """All attempts' usage: ``usage.iterations`` when a fallback ran, else the top level."""
    usage = getattr(msg, "usage", None)
    iterations = getattr(usage, "iterations", None) or []
    if iterations:
        total = Usage()
        for it in iterations:
            total = total + _usage_of(it)
        return total
    return _usage_of(usage) if usage is not None else Usage()


def _after_last_fallback(content: list) -> list:
    last = max((i for i, b in enumerate(content) if _block_type(b) == "fallback"), default=-1)
    return content[last + 1:]


def _error_for(exc: Exception, usage: Usage | None) -> ProviderError:
    """Typed SDK errors, most specific first (spec §7.2)."""
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return ProviderError("auth", "the API key was rejected", usage=usage)
    if isinstance(exc, anthropic.NotFoundError):
        return ProviderError("bad_request", "model not available", usage=usage)
    if isinstance(exc, anthropic.RateLimitError):
        retry = None
        try:
            retry = float(exc.response.headers.get("retry-after"))
        except (TypeError, ValueError, AttributeError):
            pass
        return ProviderError("rate_limited", "rate limited", retry_after=retry, usage=usage)
    if isinstance(exc, anthropic.BadRequestError):
        return ProviderError("bad_request", f"the API rejected the request: {_api_reason(exc)}", usage=usage)
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code < 300:  # an error event inside a stream that had started
            kind = _error_kind(exc)
            code = {"overloaded_error": "overloaded", "api_error": "overloaded", "rate_limit_error": "rate_limited",
                    "authentication_error": "auth", "permission_error": "auth"}.get(kind, "bad_request")
            return ProviderError(code, f"stream error {kind}", usage=usage)
        if exc.status_code >= 500:
            return ProviderError("overloaded", f"server error {exc.status_code}", usage=usage)
        return ProviderError("bad_request", f"API error {exc.status_code}", usage=usage)
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("timeout", "the API did not answer in time", usage=usage)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError("unavailable", "could not reach the API", usage=usage)
    if isinstance(exc, anthropic.APIError):
        kind = _error_kind(exc)
        code = "overloaded" if kind in ("overloaded_error", "api_error") else "bad_request"
        return ProviderError(code, f"API error {kind}", usage=usage)
    # Not typed by the SDK: transport errors raised while the stream is read, or a bug.
    if isinstance(exc, httpx2.TimeoutException):
        return ProviderError("timeout", "the stream stalled", usage=usage)
    if isinstance(exc, httpx2.TransportError):
        return ProviderError("unavailable", f"the connection broke ({type(exc).__name__})", usage=usage)
    logger.error("unexpected failure while reading the API stream", exc_info=exc)
    return ProviderError("unavailable", f"unexpected {type(exc).__name__}", usage=usage)


def _api_reason(exc) -> str:
    """The API's own words for a rejected request, for the engine log: which
    field it objected to. Cut short; the request id lets Anthropic find it."""
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    said = err.get("message") if isinstance(err, dict) else None
    said = " ".join(str(said).split())[:300] if said else "no reason given"
    request_id = getattr(exc, "request_id", None)
    return f"{said} (request {request_id})" if request_id else said


def _error_kind(exc) -> str | None:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return err.get("type")
    return None


def _cancel_env_headers(key: str) -> dict:
    """Default headers that cancel every header ``ANTHROPIC_CUSTOM_HEADERS`` names.

    The SDK merges that variable into every request whatever the caller
    passes, parsed exactly as here (``_client.py``: one ``Name: value`` per
    line); explicitly passed default headers win per name. An ``Authorization``
    header is pinned to the stored key, anything else is omitted.
    """
    out: dict = {}
    for line in os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").split("\n"):
        colon = line.find(":")
        if colon < 0:
            continue
        name = line[:colon].strip()
        out[name] = f"Bearer {key}" if name.lower() == "authorization" else anthropic.Omit()
    return out


def _so_far(seen: dict) -> Usage:
    return seen["spent"] + (seen["usage"] or Usage())


def _tool_call(block, streamed: list[str] | None) -> ToolCall:
    """The call with its input parsed strictly from the streamed text."""
    if streamed is None:  # nothing streamed (a tool without inputs): the block's own input
        value = block.input
        return ToolCall(block.id, block.name, dict(value)) if isinstance(value, dict) else \
            ToolCall(block.id, block.name, {}, invalid_json=json.dumps(value, default=str))
    text = "".join(streamed)
    value, bad = parse_tool_input(text)
    return ToolCall(block.id, block.name, value, invalid_json=bad)


class AnthropicApiProvider:
    id = "anthropic"
    label = LABEL
    caps = ProviderCaps(streaming=True, images=True, native_tools=True, prompt_cache=True, refusal=True)
    # Codes a step can end with; "not_signed_in" belongs to the CLI provider only.
    error_codes = ("unavailable", "auth", "rate_limited", "overloaded", "bad_request", "timeout", "cancelled")

    def __init__(self, http_client_factory=None, max_retries: int = 2):
        # ``http_client_factory`` lets tests put a fake transport under the real
        # SDK; the base URL is never configurable.
        self._http_client_factory = http_client_factory
        self._max_retries = max_retries
        for name in _SDK_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)

    async def health(self) -> str | None:
        return None if read_api_key() is not None else MESSAGES["no_provider"]

    def _client(self) -> anthropic.AsyncAnthropic:
        key = read_api_key()  # at call time: a replaced or removed key takes effect at once
        if key is None:
            raise ProviderError("auth", "no API key is configured")
        for name in _SDK_LOGGERS:  # ANTHROPIC_LOG may have been set after start-up
            logging.getLogger(name).setLevel(logging.WARNING)
        kwargs: dict = {"api_key": key.value, "base_url": API_BASE_URL, "timeout": CLIENT_TIMEOUT,
                        "max_retries": self._max_retries, "default_headers": _cancel_env_headers(key.value)}
        if self._http_client_factory is not None:
            kwargs["http_client"] = self._http_client_factory()
        return anthropic.AsyncAnthropic(**kwargs)

    async def step(self, req: StepRequest, on_event: EventSink, cancel: asyncio.Event) -> StepResult:
        if cancel.is_set():
            raise ProviderError("cancelled", "cancelled before the step started")
        client = self._client()
        # "spent": attempts that ended (re-issued); "usage": the attempt running now.
        seen: dict = {"usage": None, "spent": Usage()}
        work = asyncio.ensure_future(self._attempts(client, build_params(req), on_event, seen))
        stopper = asyncio.ensure_future(cancel.wait())
        try:
            done, _ = await asyncio.wait({work, stopper}, timeout=req.timeout_s,
                                         return_when=asyncio.FIRST_COMPLETED)
            if work not in done:
                work.cancel()  # leaving the stream's context closes the connection
                await asyncio.wait({work}, timeout=5)
                code = "cancelled" if stopper in done else "timeout"
                raise ProviderError(code, f"step stopped ({code})", usage=_so_far(seen))
            exc = work.exception()
            if exc is not None:
                if isinstance(exc, ProviderError):
                    raise exc
                raise _error_for(exc, _so_far(seen)) from None
            return work.result()
        finally:
            stopper.cancel()
            await client.close()

    async def _attempts(self, client, params: dict, on_event: EventSink, seen: dict) -> StepResult:
        """The request, re-issued once if the SDK cannot parse a streamed tool input."""
        for attempt in (1, 2):
            try:
                result = await self._stream(client, params, on_event, seen)
            except ValueError:  # the SDK's JSON error only: typed API errors are not ValueErrors
                seen["spent"] = _so_far(seen)
                seen["usage"] = None
                logger.warning("a streamed tool input could not be parsed (attempt %d of 2)", attempt)
                await on_event(Retract())  # the failed attempt's text is not part of the answer
                continue
            return replace(result, usage=seen["spent"] + result.usage)
        raise ProviderError("bad_request", "the model's tool input could not be parsed", usage=seen["spent"])

    async def _stream(self, client, params: dict, on_event: EventSink, seen: dict) -> StepResult:
        raw_inputs: dict[int, list[str]] = {}  # content index -> tool-input text exactly as streamed
        async with client.beta.messages.stream(**params) as stream:
            async for event in stream:
                kind = getattr(event, "type", "")
                if kind == "content_block_delta" and getattr(event.delta, "type", "") == "input_json_delta":
                    raw_inputs.setdefault(event.index, []).append(event.delta.partial_json)
                elif kind == "text":
                    if event.text:
                        await on_event(TextDelta(event.text))
                elif kind == "message_start":
                    seen["usage"] = _usage_of(event.message.usage)
                elif kind == "message_delta" and getattr(event, "usage", None) is not None:
                    start = seen["usage"] or Usage()
                    out = getattr(event.usage, "output_tokens", None)
                    seen["usage"] = Usage(start.input_tokens, int(out or 0), start.cache_read, start.cache_write)
            msg = await stream.get_final_message()
        usage = message_usage(msg)
        content = list(msg.content)
        stop = msg.stop_reason
        current = _after_last_fallback(content)
        text = "".join(getattr(b, "text", "") for b in current if _block_type(b) == "text")
        if stop == "refusal":
            await on_event(Retract())
            return StepResult(AssistantTurn("", [], raw=None), "refusal", usage)
        if stop in ("max_tokens", "model_context_window_exceeded"):
            # Keep the text; never run a tool call cut off mid-input.
            kept = [b for b in content if _block_type(b) != "tool_use"]
            if all(_block_type(b) in ("thinking", "redacted_thinking") for b in kept):
                kept = []  # thinking alone is not resent as an assistant message (a trailing run may go)
            return StepResult(AssistantTurn(text, [], raw=kept), "max_tokens", usage)
        first_current = len(content) - len(current)
        calls = [_tool_call(b, raw_inputs.get(first_current + i))
                 for i, b in enumerate(current) if _block_type(b) == "tool_use"]
        if stop == "pause_turn":
            logger.info("pause_turn without server tools; treated as end_turn")
        if stop == "tool_use" and calls:
            return StepResult(AssistantTurn(text, calls, raw=content), "tool_use", usage)
        return StepResult(AssistantTurn(text, [], raw=content), "end_turn", usage)
