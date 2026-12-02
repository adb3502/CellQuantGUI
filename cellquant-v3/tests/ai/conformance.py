"""One conformance suite for every provider (spec §7.4).

Each provider is paired with a fake *backend*: the thing on the other side of
its transport (scripted responses for the in-process fake; later a fake
``claude`` program and a local Messages-API server). A backend is scripted
with the same ``FakeStep`` list whatever its wire format, and reports what it
received as a normalised ``Received``, so every scenario reads the same for
every provider.

A provider may skip a scenario only by listing it in ``NOT_APPLICABLE``,
which ``test_not_applicable_lists_are_pinned`` pins, so the list cannot grow
silently.
"""
from __future__ import annotations

import asyncio
import base64
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol

from cellquant.ai.providers.base import (
    AssistantTurn,
    ImagePart,
    Provider,
    ProviderError,
    ProviderEvent,
    Retract,
    StepRequest,
    StepResult,
    SystemBlock,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserTurn,
)
from cellquant.ai.providers.fake import FakeProvider, FakeStep
from cellquant.ai.types import Usage

# ── Backends ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class Received:
    """What a backend got in one request, independent of wire format."""

    system_texts: list[str]
    tool_names: list[str]
    transcript_text: str
    tool_result_blocks: int  # tool results in the last user message
    error_result_blocks: int  # of those, the ones marked as errors
    images: int  # images in the last user message
    cache_marked: bool  # some system block asked for prompt caching


class Backend(Protocol):
    def script(self, steps: list[FakeStep]) -> None: ...

    def received(self) -> list[Received]: ...


def render_transcript(transcript) -> str:
    parts = []
    for turn in transcript:
        if isinstance(turn, UserTurn):
            if turn.text is not None:
                parts.append(f"[person] {turn.text}")
            for r in turn.tool_results:
                parts.append(f"[tool result {r.call_id}] {r.content}")
        else:
            parts.append(f"[assistant] {turn.text}")
            for c in turn.tool_calls:
                parts.append(f"[tool call {c.id} {c.name}] {c.input}")
    return "\n".join(parts)


class FakeBackend:
    """The in-process provider is its own backend: it records every request."""

    def __init__(self, provider: FakeProvider):
        self._provider = provider

    def script(self, steps: list[FakeStep]) -> None:
        self._provider.script = list(steps)

    def received(self) -> list[Received]:
        out = []
        for req in self._provider.requests:
            last = req.transcript[-1] if req.transcript else None
            results = last.tool_results if isinstance(last, UserTurn) else []
            out.append(Received(
                system_texts=[b.text for b in req.system],
                tool_names=[t.name for t in req.tools],
                transcript_text=render_transcript(req.transcript),
                tool_result_blocks=len(results),
                error_result_blocks=sum(r.is_error for r in results),
                images=sum(len(r.images) for r in results),
                cache_marked=any(b.cache_ttl for b in req.system),
            ))
        return out


def _fake(tmp_path: Path) -> tuple[Provider, Backend]:
    provider = FakeProvider([])
    return provider, FakeBackend(provider)


PROVIDERS: dict[str, Callable[[Path], tuple[Provider, Backend]]] = {
    "fake": _fake,
}

# Scenarios a provider cannot meaningfully run, by its declared capabilities.
NOT_APPLICABLE: dict[str, set[str]] = {
    "fake": set(),
}

# ── Helpers ────────────────────────────────────────────────────────

SYSTEM = [SystemBlock("You are CellQuant's assistant."), SystemBlock("Knowledge base.", cache_ttl="1h")]
TOOLS = [
    ToolSpec("get_current_screen", "Which screen is open.", {"type": "object", "properties": {}}),
    ToolSpec("get_settings", "Current settings.",
             {"type": "object", "properties": {"scope": {"type": "string"}}, "required": ["scope"]}),
]
# What untrusted.wrap("t", {"n": "x"}) produces (plan Task 4).
WRAPPED = '<untrusted_data source="t">{"n": "x"}</untrusted_data>'
def _green_png(size: int = 16) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\x00" + b"\x00\xc0\x00" * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


PNG_B64 = base64.b64encode(_green_png()).decode()


def request(transcript=None, timeout_s: float = 30.0) -> StepRequest:
    return StepRequest(
        system=list(SYSTEM),
        tools=list(TOOLS),
        transcript=transcript if transcript is not None else [UserTurn("What does the flow threshold do?")],
        model="claude-opus-5-5",
        effort="medium",
        timeout_s=timeout_s,
    )


class Events:
    def __init__(self):
        self.items: list[ProviderEvent] = []

    async def __call__(self, event: ProviderEvent) -> None:
        self.items.append(event)

    def text(self) -> str:
        return "".join(e.text for e in self.items if isinstance(e, TextDelta))


async def step(provider: Provider, req: StepRequest, events: Events | None = None,
               cancel: asyncio.Event | None = None) -> StepResult:
    return await provider.step(req, events or Events(), cancel or asyncio.Event())


async def expect_error(coro: Awaitable, code: str) -> ProviderError:
    try:
        await coro
    except ProviderError as exc:
        assert exc.code == code, (exc.code, code)
        return exc
    raise AssertionError(f"expected ProviderError({code!r})")


def tool_round_transcript(results: list[ToolResult]) -> list:
    calls = [ToolCall(r.call_id, "get_settings", {"scope": "segmentation"}) for r in results]
    return [UserTurn("Check my settings."), AssistantTurn("", calls), UserTurn(None, results)]


# ── Scenarios ──────────────────────────────────────────────────────


async def plain_text(provider, backend):
    backend.script([FakeStep(text="Hello there")])
    events = Events()
    result = await step(provider, request(), events)
    assert result.stop == "end_turn"
    assert result.turn.text == "Hello there" and result.turn.tool_calls == []
    assert events.text() == "Hello there"


async def streaming_deltas(provider, backend):
    backend.script([FakeStep(text="The flow threshold sets how strict the shape check is.")])
    events = Events()
    await step(provider, request(), events)
    assert sum(isinstance(e, TextDelta) for e in events.items) >= 2
    assert events.text() == "The flow threshold sets how strict the shape check is."


async def one_tool_call(provider, backend):
    backend.script([FakeStep(tool_calls=[("get_settings", {"scope": "segmentation"})])])
    result = await step(provider, request())
    assert result.stop == "tool_use"
    [call] = result.turn.tool_calls
    assert (call.name, call.input) == ("get_settings", {"scope": "segmentation"}) and call.id


async def two_tool_calls_one_turn(provider, backend):
    backend.script([FakeStep(tool_calls=[("get_settings", {"scope": "segmentation"}), ("get_current_screen", {})])])
    result = await step(provider, request())
    assert result.stop == "tool_use"
    assert [c.name for c in result.turn.tool_calls] == ["get_settings", "get_current_screen"]
    assert len({c.id for c in result.turn.tool_calls}) == 2


async def tool_results_one_user_message(provider, backend):
    backend.script([FakeStep(text="Both read.")])
    results = [ToolResult("c1", WRAPPED), ToolResult("c2", WRAPPED)]
    await step(provider, request(tool_round_transcript(results)))
    assert backend.received()[-1].tool_result_blocks == 2


async def is_error_preserved(provider, backend):
    backend.script([FakeStep(text="Let me fix that.")])
    results = [ToolResult("c1", '<untrusted_data source="error">{"message": "invalid input"}</untrusted_data>',
                          is_error=True), ToolResult("c2", WRAPPED)]
    await step(provider, request(tool_round_transcript(results)))
    got = backend.received()[-1]
    assert (got.tool_result_blocks, got.error_result_blocks) == (2, 1)


async def untrusted_wrapper_verbatim(provider, backend):
    backend.script([FakeStep(text="ok")])
    await step(provider, request(tool_round_transcript([ToolResult("c1", WRAPPED)])))
    assert WRAPPED in backend.received()[-1].transcript_text


async def system_blocks_and_cache_marks(provider, backend):
    backend.script([FakeStep(text="ok")])
    await step(provider, request())
    got = backend.received()[-1]
    assert got.system_texts == [b.text for b in SYSTEM] and got.cache_marked
    assert got.tool_names == [t.name for t in TOOLS]


async def max_tokens(provider, backend):
    backend.script([FakeStep(text="A partial answ", tool_calls=[("get_current_screen", {})], stop="max_tokens")])
    result = await step(provider, request())
    assert result.stop == "max_tokens" and result.turn.text == "A partial answ"
    assert result.turn.tool_calls == []  # a truncated tool call is never run


async def refusal(provider, backend):
    backend.script([FakeStep(text="partial", stop="refusal")])
    events = Events()
    result = await step(provider, request(), events)
    assert result.stop == "refusal"
    assert events.items and isinstance(events.items[-1], Retract)


async def cancel_within_2s(provider, backend):
    backend.script([FakeStep(text="never", delay_s=30)])
    cancel = asyncio.Event()
    asyncio.get_running_loop().call_later(0.2, cancel.set)
    start = time.monotonic()
    await expect_error(step(provider, request(), cancel=cancel), "cancelled")
    assert time.monotonic() - start < 2.0


async def timeout(provider, backend):
    backend.script([FakeStep(text="never", delay_s=30)])
    start = time.monotonic()
    await expect_error(step(provider, request(timeout_s=0.3)), "timeout")
    assert time.monotonic() - start < 2.0


async def auth_failure(provider, backend):
    backend.script([FakeStep(error=ProviderError("auth", "key rejected"))])
    await expect_error(step(provider, request()), "auth")


async def usage_mapped(provider, backend):
    usage = Usage(input_tokens=100, output_tokens=20, cache_read=30, cache_write=40)
    backend.script([FakeStep(text="ok", usage=usage)])
    result = await step(provider, request())
    assert result.usage == usage


async def images_in_tool_result(provider, backend):
    backend.script([FakeStep(text="A green square.")])
    result = ToolResult("c1", WRAPPED, images=[ImagePart("image/png", PNG_B64)])
    await step(provider, request(tool_round_transcript([result])))
    assert backend.received()[-1].images == 1


SCENARIOS: dict[str, Callable[[Provider, Backend], Awaitable[None]]] = {
    f.__name__: f
    for f in (
        plain_text, streaming_deltas, one_tool_call, two_tool_calls_one_turn, tool_results_one_user_message,
        is_error_preserved, untrusted_wrapper_verbatim, system_blocks_and_cache_marks, max_tokens, refusal,
        cancel_within_2s, timeout, auth_failure, usage_mapped, images_in_tool_result,
    )
}
