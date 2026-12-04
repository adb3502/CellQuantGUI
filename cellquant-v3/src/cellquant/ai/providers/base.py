"""The provider interface: one model step, whatever the transport.

The engine's loop (``ai/loop.py``) owns the conversation, the tools and the
budget. A provider only turns a ``StepRequest`` into a ``StepResult``,
streaming ``TextDelta`` events as text arrives and raising ``ProviderError``
with a fixed code on any failure. Every provider passes the same
conformance suite (``tests/ai/conformance.py``).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Protocol, Union, runtime_checkable

from cellquant.ai.types import Usage

# ── Request side ───────────────────────────────────────────────────


@dataclass(frozen=True)
class SystemBlock:
    text: str
    cache_ttl: Literal["1h"] | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


@dataclass(frozen=True)
class ImagePart:
    media_type: str
    data_b64: str


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str  # already wrapped by untrusted.wrap()
    images: list[ImagePart] = field(default_factory=list)
    is_error: bool = False


# ── Transcript ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict
    # The model's tool input exactly as streamed, when it is not one valid JSON
    # object; the call is then answered with an INVALID_JSON error, never run.
    invalid_json: str | None = None


@dataclass(frozen=True)
class UserTurn:
    text: str | None
    tool_results: list[ToolResult] = field(default_factory=list)


@dataclass(frozen=True)
class AssistantTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # the provider's own content, resent unchanged (preserved thinking)


Transcript = list[Union[UserTurn, AssistantTurn]]


def parse_tool_input(text: str) -> tuple[dict, str | None]:
    """A streamed tool input parsed strictly: ``(input, None)`` for one JSON
    object (empty text is ``{}``), else ``({}, text)``."""
    try:
        value = json.loads(text) if text.strip() else {}
    except ValueError:
        return {}, text
    return (value, None) if isinstance(value, dict) else ({}, text)


@dataclass(frozen=True)
class StepRequest:
    system: list[SystemBlock]
    tools: list[ToolSpec]
    transcript: Transcript
    model: str
    effort: str
    max_tokens: int = 16000
    timeout_s: float = 180.0


# ── Result side ────────────────────────────────────────────────────

StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal"]


@dataclass(frozen=True)
class StepResult:
    turn: AssistantTurn
    stop: StopReason
    usage: Usage


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Retract:
    """Discard the text streamed so far in this step (a refusal)."""


ProviderEvent = Union[TextDelta, Retract]


@dataclass(frozen=True)
class ProviderCaps:
    streaming: bool
    images: bool
    native_tools: bool
    prompt_cache: bool
    refusal: bool


# ── Errors ─────────────────────────────────────────────────────────

ErrorCode = Literal[
    "unavailable", "auth", "not_signed_in", "rate_limited", "overloaded", "bad_request", "timeout", "cancelled"
]


class ProviderError(Exception):
    """A step failed, was cancelled or timed out. ``message`` is for the engine
    log only; people see ``MESSAGES[ERROR_MESSAGE_KEYS[code]]`` (``cancelled``
    shows nothing). ``usage`` is what the
    step had already consumed (billed even though it failed), when known."""

    def __init__(self, code: ErrorCode, message: str = "", retry_after: float | None = None,
                 usage: Usage | None = None):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.usage = usage


# ── Provider ───────────────────────────────────────────────────────

EventSink = Callable[[ProviderEvent], Awaitable[None]]


@runtime_checkable
class Provider(Protocol):
    id: str
    label: str
    caps: ProviderCaps

    async def health(self) -> str | None:
        """``None`` when usable; otherwise a ``MESSAGES`` text saying why not."""
        ...

    async def step(self, req: StepRequest, on_event: EventSink, cancel: asyncio.Event) -> StepResult:
        """One model call. Raises ``ProviderError("cancelled")`` soon after
        ``cancel`` is set and ``ProviderError("timeout")`` after
        ``req.timeout_s``."""
        ...
