"""Task 2: the provider interface, the fake provider and the shared conformance suite.

Scenarios are coroutines run with ``asyncio.run``: this environment has no
pytest-asyncio, so ``async def`` tests would not run at all.
"""
from __future__ import annotations

import asyncio

import pytest

from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers import get_provider, provider_health, set_provider_for_test
from cellquant.ai.providers.base import Provider, ProviderError, UserTurn
from cellquant.ai.providers.fake import FakeProvider, FakeStep

from .conformance import NOT_APPLICABLE, PROVIDERS, SCENARIOS, Events, request


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("provider_id", PROVIDERS)
def test_conformance(provider_id, scenario, tmp_path):
    if scenario in NOT_APPLICABLE[provider_id]:
        pytest.skip(f"{provider_id}: {scenario} not applicable (declared)")
    provider, backend = PROVIDERS[provider_id](tmp_path)
    asyncio.run(SCENARIOS[scenario](provider, backend))


def test_not_applicable_lists_are_pinned():
    # Later tasks change this literal deliberately, never by accident.
    assert NOT_APPLICABLE == {"fake": set()}
    assert set(NOT_APPLICABLE) == set(PROVIDERS)


def test_scenario_list_is_complete():
    assert set(SCENARIOS) == {
        "plain_text", "streaming_deltas", "one_tool_call", "two_tool_calls_one_turn",
        "tool_results_one_user_message", "is_error_preserved", "untrusted_wrapper_verbatim",
        "system_blocks_and_cache_marks", "max_tokens", "refusal", "cancel_within_2s", "timeout",
        "auth_failure", "usage_mapped", "images_in_tool_result",
    }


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
