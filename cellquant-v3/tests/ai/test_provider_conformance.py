"""Task 2: the provider interface, the fake provider and the shared conformance suite.

Scenarios are coroutines run with ``asyncio.run``: this environment has no
pytest-asyncio, so ``async def`` tests would not run at all.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import get_args

import pytest

from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers import get_provider, provider_health, set_provider_for_test
from cellquant.ai.providers.base import ErrorCode, Provider, ProviderError, Retract, ToolCall, UserTurn
from cellquant.ai.providers.fake import FakeProvider, FakeStep
from cellquant.ai.types import Usage

from .conformance import (
    BACKEND_ERROR_CODES,
    LOOP_SCENARIOS,
    NOT_APPLICABLE,
    PROVIDERS,
    SCENARIOS,
    Events,
    FakeBackend,
    request,
)


def _applicable(scenarios):
    # A declared non-applicable scenario is not generated at all (the pinned
    # list below is the record), so the summary has no silent skips.
    return [(p, s) for p in PROVIDERS for s in scenarios if s not in NOT_APPLICABLE[p]]


@pytest.mark.parametrize("provider_id, scenario", _applicable(SCENARIOS))
def test_conformance(provider_id, scenario, tmp_path, ai_env):
    provider, backend = PROVIDERS[provider_id](tmp_path)
    asyncio.run(SCENARIOS[scenario](provider, backend))


@pytest.mark.parametrize("provider_id, scenario", _applicable(LOOP_SCENARIOS))
def test_loop_conformance(provider_id, scenario, tmp_path, ai_env):
    provider, backend = PROVIDERS[provider_id](tmp_path)
    asyncio.run(LOOP_SCENARIOS[scenario](provider, backend))


def test_not_applicable_lists_are_pinned():
    # Changed deliberately, never by accident; every entry says why.
    from cellquant.ai.providers.claude_cli import load_probe

    cli = {"streaming_deltas", "cancel_mid_stream", "cancel_during_tool_call", "refusal",
           "system_blocks_and_cache_marks", "usage_on_cancel", "usage_on_timeout", "usage_on_broken_stream",
           "refusal_never_returns_tool_calls", "tolerated_bad_tool_json", "unparseable_tool_json",
           "invalid_json_answered_as_error"}
    if not load_probe().image_blocks_ok:
        cli.add("images_in_tool_result")
    assert {p: set(s) for p, s in NOT_APPLICABLE.items()} == {"fake": set(), "claude-cli": cli, "anthropic": set()}
    assert set(NOT_APPLICABLE) == set(PROVIDERS)
    assert all(reason.strip() for skips in NOT_APPLICABLE.values() for reason in skips.values())
    assert all(s in SCENARIOS or s in LOOP_SCENARIOS for skips in NOT_APPLICABLE.values() for s in skips)


def test_scenario_list_is_complete():
    assert set(SCENARIOS) == {
        "plain_text", "streaming_deltas", "one_tool_call", "two_tool_calls_one_turn",
        "tool_results_one_user_message", "is_error_preserved", "untrusted_wrapper_verbatim",
        "system_blocks_and_cache_marks", "max_tokens", "refusal", "cancel_within_2s", "cancel_already_set",
        "cancel_mid_stream", "cancel_during_tool_call", "timeout", "auth_failure", "error_codes",
        "usage_on_error", "usage_on_cancel", "usage_on_timeout", "usage_mapped", "images_in_tool_result",
        "refusal_never_returns_tool_calls", "tolerated_bad_tool_json", "unparseable_tool_json", "stream_breaks",
        "usage_on_broken_stream",
    }


def test_error_codes_cover_the_protocol():
    assert set(BACKEND_ERROR_CODES) | {"cancelled", "timeout"} == set(get_args(ErrorCode))


def test_every_error_code_has_a_message_or_is_silent():
    from cellquant.ai.messages import ERROR_MESSAGE_KEYS, SILENT_ERROR_CODES

    assert set(ERROR_MESSAGE_KEYS) | SILENT_ERROR_CODES == set(get_args(ErrorCode))
    assert not set(ERROR_MESSAGE_KEYS) & SILENT_ERROR_CODES
    assert all(key in MESSAGES for key in ERROR_MESSAGE_KEYS.values())


# ── The suite must fail broken providers ───────────────────────────


class IgnoresCancel(FakeProvider):
    async def step(self, req, on_event, cancel):
        return await super().step(req, on_event, asyncio.Event())  # never sees the person's cancel


class DropsToolResult(FakeProvider):
    def record(self, req):
        super().record(req)
        last = self.requests[-1].transcript[-1]
        if isinstance(last, UserTurn) and last.tool_results:
            self.requests[-1].transcript[-1] = UserTurn(last.text, last.tool_results[:-1])


class SwapsCallIds(FakeProvider):
    def record(self, req):
        super().record(req)
        last = self.requests[-1].transcript[-1]
        if isinstance(last, UserTurn) and len(last.tool_results) > 1:
            ids = [r.call_id for r in last.tool_results][::-1]
            self.requests[-1].transcript[-1] = UserTurn(
                last.text, [replace(r, call_id=i) for r, i in zip(last.tool_results, ids)])


class MisreportsUsage(FakeProvider):
    async def step(self, req, on_event, cancel):
        r = await super().step(req, on_event, cancel)
        u = r.usage
        return replace(r, usage=Usage(u.output_tokens, u.input_tokens, u.cache_write, u.cache_read))


class SwallowsRefusal(FakeProvider):
    async def step(self, req, on_event, cancel):
        async def no_retract(e):
            if not isinstance(e, Retract):
                await on_event(e)

        r = await super().step(req, no_retract, cancel)
        return replace(r, stop="end_turn") if r.stop == "refusal" else r


class LosesFailureUsage(FakeProvider):
    async def step(self, req, on_event, cancel):
        try:
            return await super().step(req, on_event, cancel)
        except ProviderError as exc:
            exc.usage = None
            raise


class TrustsTolerantJson(FakeProvider):
    async def step(self, req, on_event, cancel):
        r = await super().step(req, on_event, cancel)
        calls = [replace(c, input={"scope": "segmentation"}, invalid_json=None) for c in r.turn.tool_calls]
        return replace(r, turn=replace(r.turn, tool_calls=calls))


class RunsRefusedCalls(FakeProvider):
    async def step(self, req, on_event, cancel):
        scripted = self.script[0] if self.script else None
        r = await super().step(req, on_event, cancel)
        if scripted is not None and r.stop == "refusal":
            calls = [ToolCall("x", n, dict(i)) for n, i in scripted.tool_calls]
            return replace(r, turn=replace(r.turn, tool_calls=calls))
        return r


@pytest.mark.parametrize("broken, scenario", [
    (TrustsTolerantJson, "tolerated_bad_tool_json"),
    (TrustsTolerantJson, "unparseable_tool_json"),
    (RunsRefusedCalls, "refusal_never_returns_tool_calls"),
    (LosesFailureUsage, "usage_on_broken_stream"),
    (IgnoresCancel, "cancel_within_2s"),
    (IgnoresCancel, "cancel_mid_stream"),
    (IgnoresCancel, "cancel_during_tool_call"),
    (DropsToolResult, "tool_results_one_user_message"),
    (DropsToolResult, "is_error_preserved"),
    (SwapsCallIds, "tool_results_one_user_message"),
    (MisreportsUsage, "usage_mapped"),
    (MisreportsUsage, "one_tool_call"),
    (MisreportsUsage, "max_tokens"),
    (MisreportsUsage, "refusal"),
    (SwallowsRefusal, "refusal"),
    (LosesFailureUsage, "usage_on_cancel"),
    (LosesFailureUsage, "usage_on_error"),
    (LosesFailureUsage, "usage_on_timeout"),
])
def test_suite_fails_broken_providers(broken, scenario):
    provider = broken([])
    with pytest.raises(AssertionError):
        asyncio.run(asyncio.wait_for(SCENARIOS[scenario](provider, FakeBackend(provider)), 5))


def test_fake_is_a_provider():
    assert isinstance(FakeProvider([]), Provider)


def test_fake_records_requests():
    provider = FakeProvider([FakeStep(text="one"), FakeStep(text="two")])
    transcript = [UserTurn("first")]
    asyncio.run(provider.step(request(transcript), Events(), asyncio.Event()))
    transcript.append(UserTurn("second"))  # the caller keeps appending to its own list
    asyncio.run(provider.step(request(transcript), Events(), asyncio.Event()))
    assert [len(r.transcript) for r in provider.requests] == [1, 2]
    assert provider.requests[0].model == "claude-opus-5-5" and provider.script == []


def test_fake_call_ids_unique_across_steps():
    provider = FakeProvider([FakeStep(tool_calls=[("a", {})]), FakeStep(tool_calls=[("a", {})])])
    ids = [asyncio.run(provider.step(request(), Events(), asyncio.Event())).turn.tool_calls[0].id for _ in range(2)]
    assert ids[0] != ids[1]


def test_fake_already_cancelled():
    provider = FakeProvider([FakeStep(text="x")])
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(ProviderError) as e:
        asyncio.run(provider.step(request(), Events(), cancel))
    assert e.value.code == "cancelled"


def test_provider_error_fields():
    e = ProviderError("rate_limited", "429 from upstream", retry_after=7)
    assert (e.code, e.message, e.retry_after) == ("rate_limited", "429 from upstream", 7)


def test_get_provider_override_and_health(ai_env):
    assert get_provider() is None
    fake = FakeProvider([], health_reason=None)
    set_provider_for_test(fake)
    try:
        assert get_provider() is fake
        h = asyncio.run(provider_health())
        assert (h.id, h.label, h.reason) == ("fake", fake.label, None)
        set_provider_for_test(FakeProvider([], health_reason=MESSAGES["cli_not_signed_in"]))
        assert asyncio.run(provider_health()).reason == MESSAGES["cli_not_signed_in"]
    finally:
        set_provider_for_test(None)
    assert get_provider() is None
    assert asyncio.run(provider_health()).reason == MESSAGES["no_provider"]
