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
    parse_tool_input,
)
from cellquant.ai.types import Usage

ALL_CAPS = ProviderCaps(streaming=True, images=True, native_tools=True, prompt_cache=True, refusal=True)


@dataclass(frozen=True)
class RawJson:
    """A tool input given as the exact text the model streamed (possibly not valid JSON)."""

    text: str


@dataclass
class FakeStep:
    text: str = ""
    tool_calls: list[tuple[str, dict | RawJson]] = field(default_factory=list)
    stop: StopReason | None = None  # None: "tool_use" if there are calls, else "end_turn"
    usage: Usage = field(default_factory=lambda: Usage(10, 5))
    delay_s: float = 0.0  # before any output
    stream_delay_s: float = 0.0  # after the first half of the text, mid-stream
    error: ProviderError | None = None
    # What the step had consumed when it failed, was cancelled or timed out.
    failure_usage: Usage | None = None
    # The connection breaks after the first half of the text.
    break_stream: bool = False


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

    def record(self, req: StepRequest) -> None:
        # A snapshot: the loop goes on appending to its own transcript list.
        self.requests.append(replace(req, transcript=list(req.transcript)))

    async def step(self, req: StepRequest, on_event: EventSink, cancel: asyncio.Event) -> StepResult:
        self.record(req)
        if cancel.is_set():
            raise ProviderError("cancelled", "cancelled before a fake step")
        if not self.script:
            raise AssertionError("FakeProvider: the script has no more steps")
        scripted = self.script.pop(0)
        n = self._steps
        self._steps += 1
        loop = asyncio.get_running_loop()
        deadline = loop.time() + req.timeout_s

        if scripted.delay_s > 0:
            await _wait(scripted.delay_s, deadline, cancel, scripted.failure_usage)
        if scripted.error is not None:
            if scripted.error.usage is None and scripted.failure_usage is not None:
                scripted.error.usage = scripted.failure_usage
            raise scripted.error

        half = len(scripted.text) // 2
        if scripted.text[:half]:
            await on_event(TextDelta(scripted.text[:half]))
        if scripted.stream_delay_s > 0:
            await _wait(scripted.stream_delay_s, deadline, cancel, scripted.failure_usage)
        if scripted.break_stream:
            raise ProviderError("unavailable", "the scripted connection broke", usage=scripted.failure_usage)
        if scripted.text[half:]:
            await on_event(TextDelta(scripted.text[half:]))
        calls = []
        for i, (name, inp) in enumerate(scripted.tool_calls):
            if isinstance(inp, RawJson):
                value, bad = parse_tool_input(inp.text)
                calls.append(ToolCall(f"fake-{n}-{i}", name, value, invalid_json=bad))
            else:
                calls.append(ToolCall(f"fake-{n}-{i}", name, dict(inp)))
        stop: StopReason = scripted.stop or ("tool_use" if calls else "end_turn")
        if stop in ("max_tokens", "refusal"):
            calls = []  # a tool call cut off mid-output, or in a refused reply, is never run
        if stop == "refusal":
            await on_event(Retract())
        return StepResult(AssistantTurn(scripted.text, calls, raw=None), stop, scripted.usage)


async def _wait(delay_s: float, deadline: float, cancel: asyncio.Event, usage: Usage | None) -> None:
    """Sleep ``delay_s``; ``cancelled`` as soon as ``cancel`` is set, ``timeout`` at ``deadline``."""
    loop = asyncio.get_running_loop()
    until = loop.time() + delay_s
    try:
        await asyncio.wait_for(cancel.wait(), timeout=max(0.0, min(until, deadline) - loop.time()))
    except asyncio.TimeoutError:
        pass
    else:
        raise ProviderError("cancelled", "cancelled during a fake step", usage=usage)
    if until > deadline:
        raise ProviderError("timeout", "a fake step took longer than its timeout", usage=usage)
