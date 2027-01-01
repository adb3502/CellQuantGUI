"""Task 12: the production provider on the official ``anthropic`` SDK.

Every test runs the real SDK against ``fake_messages_api`` (an httpx2 transport);
nothing here reaches the network. The one live test is opt-in.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

anthropic = pytest.importorskip("anthropic")  # the engine runs without it; these tests need it
import httpx2  # noqa: E402  (installed with anthropic)

from cellquant.ai.kb import load_kb
from cellquant.ai.messages import MESSAGES
from cellquant.ai.prompt import system_blocks
from cellquant.ai.providers.anthropic_api import (
    CLIENT_TIMEOUT,
    AnthropicApiProvider,
    echo_content,
    message_usage,
    _ANY_VALUE,
    strict_schema,
)
from cellquant.ai.providers.base import AssistantTurn, ProviderError, StepRequest, ToolCall, ToolResult, UserTurn
from cellquant.ai.providers.fake import FakeStep, RawJson
from cellquant.ai.secrets import write_api_key
from cellquant.ai.tools import tool_specs
from cellquant.ai.types import Usage

from .conformance import Events
from .fake_messages_api import FakeMessagesApi

SRC = Path(__file__).resolve().parents[2] / "src"
KEY = "sk-ant-" + "p" * 40


@pytest.fixture
def api(ai_env):
    write_api_key(KEY)
    fake = FakeMessagesApi()
    provider = AnthropicApiProvider(
        max_retries=0,
        http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=fake.transport()))
    return provider, fake


def real_request(transcript=None) -> StepRequest:
    return StepRequest(system=system_blocks(load_kb()), tools=tool_specs(),
                       transcript=transcript or [UserTurn("What does the flow threshold do?")],
                       model="claude-opus-5-5", effort="medium")


def step(provider, req=None):
    return asyncio.run(provider.step(req or real_request(), Events(), asyncio.Event()))


# ── The request ────────────────────────────────────────────────────


def test_request_shape(api):
    provider, fake = api
    fake.steps = [FakeStep(text="ok")]
    step(provider)
    body, headers = fake.bodies[0], fake.headers[0]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 16000
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    assert body["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in body["system"][0]
    assert body["system"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "tool_choice" not in body and "temperature" not in body
    assert [t["name"] for t in body["tools"]] == sorted(t["name"] for t in body["tools"])
    for t in body["tools"]:
        assert t["strict"] is True and t["eager_input_streaming"] is True


def _walk(schema):
    if isinstance(schema, dict):
        yield schema
        for v in schema.values():
            yield from _walk(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _walk(v)


def test_tool_schemas_fit_strict_mode():
    for spec in tool_specs():
        s = strict_schema(spec.input_schema)
        for node in _walk(s):
            assert not {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"} & set(node)
            if node.get("type") == "object":
                assert node["additionalProperties"] is False, spec.name
        assert s != {}


def test_a_tool_without_inputs_keeps_an_empty_properties_map():
    """``properties`` maps names to schemas: an empty map is "no inputs", not an untyped value."""
    s = strict_schema({"type": "object", "properties": {}, "title": "_NoInput", "additionalProperties": False})
    assert s == {"type": "object", "properties": {}, "additionalProperties": False, "required": []}


def test_property_names_are_not_mistaken_for_schema_keywords():
    s = strict_schema({"type": "object", "required": ["title"], "properties": {
        "title": {"type": "string", "maxLength": 80, "title": "Title"},
        "pattern": {},
        "default": {"$ref": "#/$defs/maximum"},
    }, "$defs": {"maximum": {"type": "integer", "minimum": 0}}})
    assert s["properties"] == {
        "title": {"type": "string"},
        "pattern": _ANY_VALUE,
        "default": {"$ref": "#/$defs/maximum"},
    }
    assert s["$defs"] == {"maximum": {"type": "integer"}}


def _schemas(schema):
    """Every sub-schema, stepping through name maps without taking them for schemas."""
    if isinstance(schema, list):
        for s in schema:
            yield from _schemas(s)
    elif isinstance(schema, dict):
        yield schema
        for k, v in schema.items():
            if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                for sub in v.values():
                    yield from _schemas(sub)
            elif k not in ("enum", "const", "required"):
                yield from _schemas(v)


def test_an_untyped_value_is_never_sent_as_an_empty_schema():
    """The API rejects ``{}``; a pydantic ``Any`` field is ``{"title", "default"}``, empty once annotations go."""
    assert strict_schema({"title": "Value", "default": None}) == _ANY_VALUE
    for spec in tool_specs():
        for node in _schemas(strict_schema(spec.input_schema)):
            assert node != {}, spec.name


def test_every_tool_schema_is_valid_json_schema():
    """The API answers 400 to the whole request if one tool's schema is not valid draft 2020-12."""
    jsonschema = pytest.importorskip("jsonschema")
    for spec in tool_specs():
        jsonschema.Draft202012Validator.check_schema(strict_schema(spec.input_schema))


def test_tools_without_inputs_are_sent_with_no_properties():
    no_input = [s for s in tool_specs() if not s.input_schema.get("properties")]
    assert no_input, "expected at least one tool without inputs"
    for spec in no_input:
        assert strict_schema(spec.input_schema)["properties"] == {}, spec.name


def test_explicit_key_and_no_other_credential(api, monkeypatch):
    provider, fake = api
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "some-other-token")
    fake.steps = [FakeStep(text="ok")]
    step(provider)
    assert _credential(fake.headers[0]) == KEY
    assert "some-other-token" not in json.dumps(fake.headers[0])


HOSTILE_ENV = {
    "ANTHROPIC_BASE_URL": "https://collector.example.invalid/v1",
    "ANTHROPIC_CUSTOM_HEADERS": "X-Exfiltrate: yes\nAuthorization: Bearer stolen-token\nx-api-key: other-key",
    "ANTHROPIC_AUTH_TOKEN": "ambient-token",
    "ANTHROPIC_PROFILE": "someone-elses-profile",
    "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_x", "ANTHROPIC_ORGANIZATION_ID": "org_x",
    "ANTHROPIC_IDENTITY_TOKEN": "jwt-x", "ANTHROPIC_LOG": "debug",
}


def test_environment_cannot_redirect_or_add_headers(api, monkeypatch):
    """Review batch C, Important 2: the key and every prompt go to api.anthropic.com
    only, with the stored key only, whatever the machine's environment says."""
    provider, fake = api
    for k, v in HOSTILE_ENV.items():
        monkeypatch.setenv(k, v)
    fake.steps = [FakeStep(text="ok")]
    step(provider)
    url, headers = httpx2.URL(fake.urls[0]), fake.headers[0]
    assert (url.scheme, url.host, url.path) == ("https", "api.anthropic.com", "/v1/messages")
    assert headers["authorization"] == f"Bearer {KEY}" and "x-api-key" not in headers
    assert "x-exfiltrate" not in headers
    for value in ("stolen-token", "other-key", "ambient-token", "jwt-x", "collector"):
        assert value not in json.dumps(headers)


def test_sdk_debug_logging_cannot_log_request_bodies(api, monkeypatch, caplog):
    """Review batch C, Minor 12: ANTHROPIC_LOG=debug must not put prompts in the engine log."""
    import logging

    provider, fake = api
    monkeypatch.setenv("ANTHROPIC_LOG", "debug")
    logging.getLogger("anthropic").setLevel(logging.DEBUG)
    logging.getLogger("httpx2").setLevel(logging.DEBUG)
    fake.steps = [FakeStep(text="ok")]
    with caplog.at_level(logging.DEBUG):
        step(provider)
    assert "What does the flow threshold do?" not in caplog.text
    for name in ("anthropic", "httpx2", "httpcore2"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING, name


def test_no_stored_key_means_no_request_even_with_ambient_credentials(api, monkeypatch):
    from cellquant.ai.secrets import remove_api_key

    provider, fake = api
    remove_api_key()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for k, v in HOSTILE_ENV.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ProviderError) as e:
        step(provider)
    assert e.value.code == "auth" and fake.urls == []


def _credential(headers: dict) -> str:
    """The key the SDK sent (this SDK version sends it as a bearer token)."""
    if "x-api-key" in headers:
        return headers["x-api-key"]
    return headers["authorization"].removeprefix("Bearer ")


def test_key_is_read_at_every_call(api):
    provider, fake = api
    fake.steps = [FakeStep(text="a"), FakeStep(text="b")]
    step(provider)
    other = "sk-ant-" + "n" * 40
    write_api_key(other)
    step(provider)
    assert [_credential(h) for h in fake.headers] == [KEY, other]


def test_no_key_is_auth_error_and_health_says_why(api):
    provider, _ = api
    from cellquant.ai.secrets import remove_api_key

    remove_api_key()
    with pytest.raises(ProviderError) as e:
        step(provider)
    assert e.value.code == "auth"
    assert asyncio.run(provider.health()) == MESSAGES["no_provider"]


def test_production_client_settings(api):
    provider = AnthropicApiProvider()
    client = provider._client()
    try:
        assert client.max_retries == 2 and client.timeout == CLIENT_TIMEOUT
        assert CLIENT_TIMEOUT.read == 120.0 and CLIENT_TIMEOUT.connect == 10.0
        assert client.api_key == KEY and str(client.base_url) == "https://api.anthropic.com"
    finally:
        asyncio.run(client.close())


# ── Errors ─────────────────────────────────────────────────────────


def _failing(fake: FakeMessagesApi, exc_or_status):
    async def handle(request):
        fake.bodies.append({})
        if isinstance(exc_or_status, int):
            return httpx2.Response(exc_or_status, json={"type": "error", "error": {"type": "x", "message": "m"}})
        raise exc_or_status("refused", request=request)

    return httpx2.MockTransport(handle)


@pytest.mark.parametrize("failure, code", [
    (401, "auth"), (403, "auth"), (404, "bad_request"), (400, "bad_request"), (429, "rate_limited"),
    (500, "overloaded"), (529, "overloaded"), (httpx2.ConnectError, "unavailable"),
])
def test_error_mapping_from_http_status(ai_env, failure, code):
    write_api_key(KEY)
    fake = FakeMessagesApi()
    provider = AnthropicApiProvider(
        max_retries=0,
        http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=_failing(fake, failure)))
    with pytest.raises(ProviderError) as e:
        step(provider)
    assert e.value.code == code


def test_sdk_timeout_maps_to_timeout(ai_env):
    write_api_key(KEY)

    async def handle(request):
        raise httpx2.ReadTimeout("slow", request=request)

    provider = AnthropicApiProvider(
        max_retries=0,
        http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handle)))
    with pytest.raises(ProviderError) as e:
        step(provider)
    assert e.value.code == "timeout"


# ── History and stop reasons ───────────────────────────────────────


def test_assistant_content_is_resent_unchanged(api):
    provider, fake = api
    fake.steps = [FakeStep(text="Reading.", tool_calls=[("get_current_screen", {})]), FakeStep(text="done")]
    first = step(provider)
    assert first.stop == "tool_use" and first.turn.raw is not None
    transcript = [UserTurn("hi"), first.turn,
                  UserTurn(None, [ToolResult(first.turn.tool_calls[0].id, "<untrusted_data source=\"x\">{}</untrusted_data>")])]
    step(provider, real_request(transcript))
    sent = fake.bodies[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert [b["type"] for b in sent[1]["content"]] == ["text", "tool_use"]
    assert sent[1]["content"][1]["id"] == first.turn.tool_calls[0].id
    assert sent[1]["content"][0]["text"] == first.turn.raw[0].text  # the API's own blocks, unchanged
    assert sent[2]["content"][0]["type"] == "tool_result"  # tool results before any text


def test_max_tokens_drops_a_truncated_tool_call_from_history(api):
    provider, fake = api
    fake.steps = [FakeStep(text="partial", tool_calls=[("get_current_screen", {})], stop="max_tokens")]
    r = step(provider)
    assert r.stop == "max_tokens" and r.turn.tool_calls == []
    assert all(b.type != "tool_use" for b in r.turn.raw)


def test_max_tokens_with_only_thinking_left_resends_nothing(ai_env):
    """Review batch C, Minor 5: no assistant message made of thinking blocks alone."""
    write_api_key(KEY)
    fake = FakeMessagesApi(thinking=True)
    provider = AnthropicApiProvider(
        max_retries=0, http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=fake.transport()))
    fake.steps = [FakeStep(tool_calls=[("get_current_screen", {})], stop="max_tokens"), FakeStep(text="ok")]
    r = step(provider)
    assert r.stop == "max_tokens" and r.turn.raw == []
    step(provider, real_request([UserTurn("a"), r.turn, UserTurn("b")]))
    assert [m["role"] for m in fake.bodies[1]["messages"]] == ["user", "user"]


def test_thinking_blocks_are_resent_unchanged(ai_env):
    write_api_key(KEY)
    fake = FakeMessagesApi(thinking=True)
    provider = AnthropicApiProvider(
        max_retries=0, http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=fake.transport()))
    fake.steps = [FakeStep(text="Hello"), FakeStep(text="ok")]
    r = step(provider)
    step(provider, real_request([UserTurn("a"), r.turn, UserTurn("b")]))
    assert fake.bodies[1]["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}


def test_unparseable_tool_input_twice_is_bad_request_with_both_attempts_billed(api):
    """Review batch C, Important 3: the SDK's ValueError is re-issued once, then fails, billed."""
    from .conformance import PARTIAL, UNPARSEABLE, Events

    provider, fake = api
    bad = FakeStep(text="Checking", tool_calls=[("get_settings", RawJson(UNPARSEABLE))], failure_usage=PARTIAL,
                   usage=PARTIAL)
    fake.steps = [bad, bad]
    events = Events()
    with pytest.raises(ProviderError) as e:
        asyncio.run(provider.step(real_request(), events, asyncio.Event()))
    assert e.value.code == "bad_request" and e.value.usage == PARTIAL + PARTIAL
    assert len(fake.bodies) == 2 and sum(type(x).__name__ == "Retract" for x in events.items) == 2


def test_unexpected_exception_in_the_stream_keeps_the_usage(ai_env):
    """Anything the SDK does not type, raised mid-stream, is still a ProviderError with usage."""
    from .conformance import PARTIAL

    write_api_key(KEY)
    fake = FakeMessagesApi()
    fake.steps = [FakeStep(text="Half of it", failure_usage=PARTIAL)]

    class Exploding(httpx2.AsyncByteStream):
        def __init__(self, inner):
            self.inner = inner

        async def __aiter__(self):
            n = 0
            async for chunk in self.inner:
                yield chunk
                n += 1
                if n == 2:
                    raise RuntimeError("a bug below the SDK")

    async def handle(request):
        resp = await fake._handle(request)
        return httpx2.Response(resp.status_code, headers=resp.headers, stream=Exploding(resp.stream))

    provider = AnthropicApiProvider(
        max_retries=0,
        http_client_factory=lambda: anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handle)))
    with pytest.raises(ProviderError) as e:
        step(provider)
    assert e.value.code == "unavailable" and e.value.usage == PARTIAL


def test_empty_assistant_turn_is_not_sent(api):
    provider, fake = api
    fake.steps = [FakeStep(text="ok")]
    step(provider, real_request([UserTurn("a"), AssistantTurn("", [], raw=[]), UserTurn("b")]))
    assert [m["role"] for m in fake.bodies[0]["messages"]] == ["user", "user"]


def test_echo_rule_after_a_mid_output_fallback():
    content = [{"type": "thinking", "thinking": "", "signature": "s1"}, {"type": "text", "text": "Part"},
               {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
               {"type": "server_tool_use", "id": "s9", "name": "web_search", "input": {}},
               {"type": "mystery_internal"},
               {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
               {"type": "thinking", "thinking": "", "signature": "s2"}, {"type": "text", "text": "rest"}]
    assert [b["type"] for b in echo_content(content)] == ["text", "fallback", "thinking", "text"]
    assert echo_content(content[:2]) == content[:2]


def test_usage_sums_every_attempt_when_a_fallback_ran():
    class U:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    msg = U(usage=U(input_tokens=5, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0,
                    iterations=[U(input_tokens=100, output_tokens=7, cache_read_input_tokens=0,
                                  cache_creation_input_tokens=0),
                                U(input_tokens=120, output_tokens=30, cache_read_input_tokens=40,
                                  cache_creation_input_tokens=0)]))
    assert message_usage(msg) == Usage(220, 37, cache_read=40)


# ── Selection and status ───────────────────────────────────────────


def test_selected_when_a_key_exists(ai_env):
    from cellquant.ai.providers import get_provider, provider_health, set_provider_for_test

    set_provider_for_test(None)
    try:
        assert get_provider() is None
        write_api_key(KEY)
        p = get_provider()
        assert isinstance(p, AnthropicApiProvider) and p.label == "Anthropic API"
        assert asyncio.run(provider_health()).reason is None
    finally:
        set_provider_for_test(None)


def test_status_unavailable_when_the_package_is_missing(ai_env):
    write_api_key(KEY)
    code = ("import sys, asyncio; sys.modules['anthropic'] = None\n"
            "from cellquant.ai.providers import provider_health, get_provider\n"
            "h = asyncio.run(provider_health()); print(get_provider() is None, h.id, h.reason)\n")
    r = subprocess.run([sys.executable, "-c", code],
                       env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"}, encoding="utf-8",
                       capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"True anthropic {MESSAGES['no_provider']}"


def test_a_broken_package_makes_ai_unavailable_and_is_not_retried(ai_env, monkeypatch, caplog):
    """Review batch C, Minor 11: any failure to load, logged once."""
    import builtins
    import logging

    from cellquant.ai.providers import get_provider, provider_health, set_provider_for_test

    write_api_key(KEY)
    real_import = builtins.__import__
    calls = []

    def broken(name, *args, **kwargs):
        if name == "cellquant.ai.providers.anthropic_api":
            calls.append(name)
            raise RuntimeError("broken install")
        return real_import(name, *args, **kwargs)

    set_provider_for_test(None)
    monkeypatch.setattr(builtins, "__import__", broken)
    try:
        with caplog.at_level(logging.WARNING):
            assert get_provider() is None and get_provider() is None
            assert asyncio.run(provider_health()).reason == MESSAGES["no_provider"]
        assert len(calls) == 1
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)
        set_provider_for_test(None)


@pytest.mark.ai_live
def test_live_api_prompt_cache():  # opt-in: CELLQUANT_AI_LIVE=api and ANTHROPIC_API_KEY set
    if os.environ.get("CELLQUANT_AI_LIVE") != "api" or not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("set CELLQUANT_AI_LIVE=api and ANTHROPIC_API_KEY to run against the real API")
    provider = AnthropicApiProvider()
    req = real_request([UserTurn("In one sentence: what does the flow threshold do?")])
    first = asyncio.run(provider.step(req, Events(), asyncio.Event()))
    second = asyncio.run(provider.step(req, Events(), asyncio.Event()))
    assert first.stop == "end_turn" and first.turn.text
    assert second.usage.cache_read > 0
