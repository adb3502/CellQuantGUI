"""A scripted, in-process provider for tests and offline evals.

Each ``step`` call consumes the next ``FakeStep`` of the script and records
the request it was given, so tests can assert on exactly what a real
provider would have been sent.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace

from cellquant.ai.providers.base import (
    AssistantTurn,
    EventSink,
    ProviderCaps,
    ProviderError,
    Retract,
    StepRequest,
    StepResult,
    StopReason,
    TextDelta,
    ToolCall,
)
from cellquant.ai.types import Usage

ALL_CAPS = ProviderCaps(streaming=True, images=True, native_tools=True, prompt_cache=True, refusal=True)


@dataclass
class FakeStep:
    text: str = ""
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    stop: StopReason | None = None  # None: "tool_use" if there are calls, else "end_turn"
    usage: Usage = field(default_factory=lambda: Usage(10, 5))
    delay_s: float = 0.0
    error: ProviderError | None = None


class FakeProvider:
    id = "fake"
    label = "Fake provider (tests)"

    def __init__(self, script: list[FakeStep], caps: ProviderCaps = ALL_CAPS, health_reason: str | None = None):
        self.script = list(script)
        self.caps = caps
        self.requests: list[StepRequest] = []
        self._health_reason = health_reason
        self._steps = 0

    async def health(self) -> str | None:
        return self._health_reason

    async def step(self, req: StepRequest, on_event: EventSink, cancel: asyncio.Event) -> StepResult:
        # A snapshot: the loop goes on appending to its own transcript list.
        self.requests.append(replace(req, transcript=list(req.transcript)))
        if cancel.is_set():
            raise ProviderError("cancelled", "cancelled before a fake step")
        if not self.script:
            raise AssertionError("FakeProvider: the script has no more steps")
        scripted = self.script.pop(0)
        n = self._steps
        self._steps += 1

        if scripted.delay_s > 0:
            await _wait(scripted.delay_s, req.timeout_s, cancel)
        if scripted.error is not None:
            raise scripted.error

        if scripted.text:
            half = len(scripted.text) // 2
            for part in (scripted.text[:half], scripted.text[half:]):
                if part:
                    await on_event(TextDelta(part))
        calls = [ToolCall(f"fake-{n}-{i}", name, dict(inp)) for i, (name, inp) in enumerate(scripted.tool_calls)]
        stop: StopReason = scripted.stop or ("tool_use" if calls else "end_turn")
        if stop == "max_tokens":
            calls = []  # a tool call cut off mid-output is never run
        if stop == "refusal":
            await on_event(Retract())
        return StepResult(AssistantTurn(scripted.text, calls, raw=None), stop, scripted.usage)


async def _wait(delay_s: float, timeout_s: float, cancel: asyncio.Event) -> None:
    """Sleep ``delay_s``, ending early on cancel (``cancelled``) or after ``timeout_s`` (``timeout``)."""
    try:
        await asyncio.wait_for(cancel.wait(), timeout=min(delay_s, timeout_s))
    except asyncio.TimeoutError:
        pass
    else:
        raise ProviderError("cancelled", "cancelled during a fake step")
    if delay_s > timeout_s:
        raise ProviderError("timeout", "a fake step took longer than its timeout")
