"""Task 1: AI settings, API key storage, consent, usage ledger, status and admin endpoints."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cellquant import paths
from cellquant.ai.config import AiSettings, selected_provider_id
from cellquant.ai.messages import MESSAGES
from cellquant.ai.notice import NOTICE_VERSION, notice_text
from cellquant.ai.secrets import ApiKey, install_key_redaction, read_api_key, write_api_key
from cellquant.ai.store import add_usage, load_settings, units_today, usage_for_day
from cellquant.ai.types import Usage

from .conftest import API, LAUNCH_HEADER, activity_rows, auth_headers, last_activity_action, user_id

SRC = Path(__file__).resolve().parents[2] / "src"
DEFAULTS = {
    "enabled": True,
    "previews_enabled": True,
    "daily_budget": 300_000,
    "model": "claude-opus-5-5",
    "effort": "medium",
}
KEY = "sk-ant-" + "x" * 40


def put_key(client, headers, value):
    return client.put(f"{API}/ai/admin/key", json={"api_key": value}, headers=headers)


# ── settings ───────────────────────────────────────────────────────


def test_settings_defaults(ai_env):
    assert asyncio.run(load_settings()) == AiSettings(True, True, 300_000, "claude-opus-5-5", "medium")


def test_admin_settings_roundtrip_and_validation(client):
    a = auth_headers(client, "admin", "admin")
    url = f"{API}/ai/admin/settings"
    assert client.put(url, json={**DEFAULTS, "model": "gpt-4"}, headers=a).status_code == 422
    assert client.put(url, json={**DEFAULTS, "effort": "max"}, headers=a).status_code == 422
    assert client.put(url, json={**DEFAULTS, "daily_budget": 5}, headers=a).status_code == 422
    assert client.put(url, json={**DEFAULTS, "daily_budget": 20_000_000}, headers=a).status_code == 422
    assert client.put(url, json={**DEFAULTS, "surprise": 1}, headers=a).status_code == 422
    r = client.put(url, json={**DEFAULTS, "daily_budget": 50_000, "model": "claude-sonnet-5-5"}, headers=a)
    assert r.status_code == 200, r.text
    state = client.get(url, headers=a).json()
    assert state["settings"]["daily_budget"] == 50_000
    assert state["settings"]["model"] == "claude-sonnet-5-5"
    assert last_activity_action() == "ai_settings"


def test_non_admin_cannot_change_settings(client):
    bob = auth_headers(client, "bob")
    assert client.put(f"{API}/ai/admin/settings", json=DEFAULTS, headers=bob).status_code == 403
    assert client.get(f"{API}/ai/admin/settings", headers=bob).status_code == 403
    assert put_key(client, bob, KEY).status_code == 403
    assert client.delete(f"{API}/ai/admin/key", headers=bob).status_code == 403
    assert client.get(f"{API}/ai/admin/usage", headers=bob).status_code == 403
    for method, url in (("GET", "settings"), ("PUT", "settings"), ("PUT", "key"), ("DELETE", "key"),
                        ("GET", "usage")):
        assert client.request(method, f"{API}/ai/admin/{url}").status_code == 401  # not signed in
    assert not paths.ai_key_path().exists()


# ── API key ────────────────────────────────────────────────────────


def test_key_written_atomically_never_returned(client):
    a = auth_headers(client, "admin", "admin")
    assert put_key(client, a, KEY).status_code == 204
    assert paths.ai_key_path().read_text(encoding="ascii") == KEY
    # Nothing but the key file is left behind in the shared folder.
    assert sorted(p.name for p in paths.data_dir().iterdir() if "anthropic" in p.name) == ["anthropic.key"]
    for url in ("/ai/admin/settings", "/ai/status", "/ai/admin/usage"):
        text = client.get(f"{API}{url}", headers=a).text
        assert KEY not in text and "sk-ant" not in text and "x" * 8 not in text
    state = client.get(f"{API}/ai/admin/settings", headers=a).json()
    assert state["key_configured"] is True and state["key_source"] == "file"
    assert last_activity_action() == "ai_key_set"
    assert "sk-ant" not in json.dumps(activity_rows())


def test_replaced_key_is_read_at_request_time(client):
    a = auth_headers(client, "admin", "admin")
    assert put_key(client, a, KEY).status_code == 204
    second = "sk-ant-" + "z" * 30
    assert put_key(client, a, second).status_code == 204
    assert read_api_key().value == second


def test_bad_key_format_rejected(client):
    a = auth_headers(client, "admin", "admin")
    for bad in ("hello", "sk-ant-short", "sk-ant-" + "x" * 30 + " spaces inside", ""):
        r = put_key(client, a, bad)
        assert r.status_code == 422
        if bad:
            assert bad not in r.text
    assert not paths.ai_key_path().exists()


def test_malformed_key_body_never_echoed(client):
    """FastAPI's own 422 echoes the input; the key route must not."""
    a = auth_headers(client, "admin", "admin")
    for body in ({"key": KEY}, {"api_key": [KEY]}, {"api_key": KEY, "x": 1}, KEY):
        r = client.put(f"{API}/ai/admin/key", json=body, headers=a)
        assert r.status_code == 422
        assert "sk-ant" not in r.text
    r = client.put(f"{API}/ai/admin/key", content=b'{"api_key": "' + KEY.encode(), headers=a)
    assert r.status_code == 422 and "sk-ant" not in r.text
    assert not paths.ai_key_path().exists()


def test_write_never_opens_an_existing_file(ai_env, monkeypatch):
    """The key goes into a file created exclusively under an unpredictable
    name: a file planted at that name is refused, not written through."""
    from cellquant.ai import secrets as ai_secrets

    monkeypatch.setattr(ai_secrets._random, "token_hex", lambda n: "f" * (2 * n))
    target = paths.ai_key_path()
    planted = target.with_name(f"{target.name}.tmp-{os.getpid()}-{'f' * 16}")
    planted.write_text("planted", encoding="ascii")
    with pytest.raises(FileExistsError):
        write_api_key(KEY)
    assert planted.read_text(encoding="ascii") == "planted"
    assert not target.exists()


def test_write_replaces_existing_key_file(ai_env):
    paths.ai_key_path().write_text("sk-ant-" + "o" * 30, encoding="ascii")
    write_api_key(KEY)
    assert paths.ai_key_path().read_text(encoding="ascii") == KEY
    assert [p.name for p in paths.data_dir().iterdir() if p.name.startswith("anthropic")] == ["anthropic.key"]


def test_env_key_wins_and_delete_removes_file_only(client, monkeypatch):
    a = auth_headers(client, "admin", "admin")
    assert put_key(client, a, KEY).status_code == 204
    env_key = "sk-ant-" + "e" * 30
    monkeypatch.setenv("ANTHROPIC_API_KEY", env_key)
    state = client.get(f"{API}/ai/admin/settings", headers=a).json()
    assert state["key_source"] == "env" and env_key not in json.dumps(state)
    assert client.delete(f"{API}/ai/admin/key", headers=a).status_code == 204
    assert not paths.ai_key_path().exists()
    state = client.get(f"{API}/ai/admin/settings", headers=a).json()
    assert state["key_configured"] is True and state["key_source"] == "env"
    assert last_activity_action() == "ai_key_removed"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    state = client.get(f"{API}/ai/admin/settings", headers=a).json()
    assert state["key_configured"] is False and state["key_source"] is None


def test_key_redacted_in_logs(caplog):
    k = "sk-ant-" + "r" * 32
    install_key_redaction(k)
    install_key_redaction(k)  # idempotent
    with caplog.at_level(logging.INFO):
        logging.getLogger("x").error("k=%s", k)
        logging.getLogger("y.z").warning(f"inline {k} here")
        try:
            raise RuntimeError(f"failed with {k}")
        except RuntimeError:
            logging.getLogger("x").exception("boom")
    assert k not in caplog.text and "***" in caplog.text
    assert "failed with ***" in caplog.text


def test_redaction_keeps_other_records_intact(caplog):
    install_key_redaction("sk-ant-" + "q" * 32)
    with caplog.at_level(logging.INFO):
        logging.getLogger("x").info("%s - %s %d", "a", "b", 3)
    assert caplog.records[-1].args == ("a", "b", 3)
    assert "a - b 3" in caplog.text


def test_api_key_repr_redacted():
    k = ApiKey("sk-ant-" + "y" * 30, "env")
    assert "sk-ant" not in repr(k) and "sk-ant" not in str(k)


def test_read_key_ignores_invalid_file(ai_env):
    paths.ai_key_path().write_text("not a key", encoding="ascii")
    assert read_api_key() is None
    paths.ai_key_path().write_text(KEY + "\r\n", encoding="ascii")
    assert read_api_key() == ApiKey(KEY, "file")


# ── status ─────────────────────────────────────────────────────────


def test_status_without_provider(client):
    s = client.get(f"{API}/ai/status", headers=auth_headers(client, "bob")).json()
    assert s["available"] is False and s["reason"] == MESSAGES["no_provider"]
    assert s["provider"] is None and s["consent_required"] is True
    assert client.get("/api/health").status_code == 200


def test_status_with_key(client):
    a = auth_headers(client, "admin", "admin")
    assert put_key(client, a, KEY).status_code == 204
    s = client.get(f"{API}/ai/status", headers=auth_headers(client, "bob")).json()
    assert s["available"] is True and s["reason"] is None
    assert (s["provider"], s["provider_label"]) == ("anthropic", "Anthropic API")
    assert s["daily_budget"] == 300_000 and s["used_today"] == 0
    assert s["notice_version"] == NOTICE_VERSION and s["notice"]["title"] == "Before you use the assistant"


def test_status_disabled_by_admin(client):
    a = auth_headers(client, "admin", "admin")
    assert put_key(client, a, KEY).status_code == 204
    assert client.put(f"{API}/ai/admin/settings", json={**DEFAULTS, "enabled": False}, headers=a).status_code == 200
    s = client.get(f"{API}/ai/status", headers=auth_headers(client, "bob")).json()
    assert s["available"] is False and s["enabled"] is False and s["reason"] == MESSAGES["disabled"]


def test_status_requires_login(client):
    assert client.get(f"{API}/ai/status").status_code == 401


def test_ai_routes_behind_launch_token(client):
    bob = auth_headers(client, "bob")
    r = client.get(f"{API}/ai/status", headers={**bob, LAUNCH_HEADER: "wrong"})
    assert r.status_code == 401 and r.json() == {"detail": "launch token required"}


# ── consent ────────────────────────────────────────────────────────


def test_consent_per_login(client):  # Review Focus 2
    alice, bob = auth_headers(client, "alice"), auth_headers(client, "bob")
    assert client.get(f"{API}/ai/status", headers=alice).json()["consent_required"] is True
    r = client.post(f"{API}/ai/consent", json={"notice_version": NOTICE_VERSION}, headers=alice)
    assert r.status_code == 204
    assert client.get(f"{API}/ai/status", headers=alice).json()["consent_required"] is False
    assert client.get(f"{API}/ai/status", headers=bob).json()["consent_required"] is True
    assert client.post(f"{API}/ai/consent", json={"notice_version": 0}, headers=alice).status_code == 409
    assert client.post(f"{API}/ai/consent", json={"notice_version": NOTICE_VERSION}).status_code == 401


def test_consent_without_previews_does_not_cover_previews(client):
    a, alice = auth_headers(client, "admin", "admin"), auth_headers(client, "alice")
    url = f"{API}/ai/admin/settings"
    assert client.put(url, json={**DEFAULTS, "previews_enabled": False}, headers=a).status_code == 200
    assert client.post(f"{API}/ai/consent", json={"notice_version": NOTICE_VERSION}, headers=alice).status_code == 204
    assert client.get(f"{API}/ai/status", headers=alice).json()["consent_required"] is False
    assert client.put(url, json=DEFAULTS, headers=a).status_code == 200  # previews back on
    s = client.get(f"{API}/ai/status", headers=alice).json()
    assert s["consent_required"] is True and "preview" in s["notice"]["body"]
    assert client.post(f"{API}/ai/consent", json={"notice_version": NOTICE_VERSION}, headers=alice).status_code == 204
    assert client.get(f"{API}/ai/status", headers=alice).json()["consent_required"] is False


def test_data_categories_in_usage_ledger(ai_env):
    from cellquant.ai.store import add_data_use

    asyncio.run(add_usage(1, "a", Usage(10, 0), day="2026-12-02"))
    asyncio.run(add_data_use(1, "a", {"questions", "image_previews"}, day="2026-12-02"))
    asyncio.run(add_data_use(1, "a", {"questions"}, day="2026-12-02"))
    [row] = asyncio.run(usage_for_day("2026-12-02"))
    assert row.data_categories == {"image_previews": 1, "questions": 2}


def test_notice_variants():
    full = notice_text(True, "anthropic")
    assert "reduced-size preview" in full.body and "image_previews" in full.categories
    off = notice_text(False, "anthropic")
    assert "preview" not in off.body and "image_previews" not in off.categories
    assert "and recent error messages from CellQuant." in off.body
    assert "Claude Code on this Windows account" in notice_text(True, "claude-cli").body
    assert "Claude Code" not in full.body
    assert full.body.startswith("To answer you, CellQuant sends the following to Anthropic, the company that makes Claude:")
    assert full.body.endswith("Don't use the assistant for data that must not leave the lab.")


# ── usage ledger ───────────────────────────────────────────────────


def test_usage_units_formula():
    assert Usage(1000, 200, cache_read=5000, cache_write=300).units() == 2000
    assert Usage(0, 0, cache_read=1).units() == 1  # cache reads round up
    assert Usage(1, 2, 3, 4) + Usage(10, 20, 30, 40) == Usage(11, 22, 33, 44)


def test_usage_units_and_day_rollover(ai_env):
    assert asyncio.run(add_usage(1, "a", Usage(1000, 200, cache_read=5000, cache_write=300), day="2026-12-02")) == 2000
    assert asyncio.run(add_usage(1, "a", Usage(10, 0), day="2026-12-03")) == 10
    assert asyncio.run(add_usage(1, "a", Usage(5, 0), requests=2, day="2026-12-03")) == 15
    rows = asyncio.run(usage_for_day("2026-12-03"))
    assert [(r.username, r.units, r.requests) for r in rows] == [("a", 15, 3)]


def test_units_today_counts_only_today(ai_env):
    asyncio.run(add_usage(7, "g", Usage(100, 0), day="2000-01-01"))
    assert asyncio.run(units_today(7)) == 0
    asyncio.run(add_usage(7, "g", Usage(100, 0)))
    assert asyncio.run(units_today(7)) == 100


def test_admin_usage_endpoint(client):
    a = auth_headers(client, "admin", "admin")
    asyncio.run(add_usage(user_id("admin"), "admin", Usage(50, 0), day="2026-12-01"))
    rows = client.get(f"{API}/ai/admin/usage", params={"day": "2026-12-01"}, headers=a).json()
    assert rows == [{"username": "admin", "units": 50, "requests": 1, "data_categories": {}}]
    assert client.get(f"{API}/ai/admin/usage", params={"day": "yesterday"}, headers=a).status_code == 422
    assert client.get(f"{API}/ai/admin/usage", headers=a).json() == []


def test_status_reports_usage_for_this_login_only(client):
    alice, bob = auth_headers(client, "alice"), auth_headers(client, "bob")
    asyncio.run(add_usage(user_id("alice"), "alice", Usage(1234, 0)))
    assert client.get(f"{API}/ai/status", headers=alice).json()["used_today"] == 1234
    assert client.get(f"{API}/ai/status", headers=bob).json()["used_today"] == 0


# ── provider selection ─────────────────────────────────────────────


def test_selected_provider(ai_env, monkeypatch, caplog):
    assert selected_provider_id() is None
    paths.ai_key_path().write_text(KEY, encoding="ascii")
    assert selected_provider_id() == "anthropic"
    monkeypatch.setenv("CELLQUANT_AI_PROVIDER", "claude-cli")
    assert selected_provider_id() == "claude-cli"
    monkeypatch.setenv("CELLQUANT_AI_PROVIDER", "openai-unknown-for-test")
    with caplog.at_level(logging.WARNING):
        assert selected_provider_id() == "anthropic"
        assert selected_provider_id() == "anthropic"
    assert caplog.text.count("CELLQUANT_AI_PROVIDER") == 1


# ── packaging ──────────────────────────────────────────────────────


def test_engine_imports_without_anthropic(ai_env):
    code = (
        "import sys; sys.modules['anthropic'] = None\n"
        "from cellquant.api.app import create_app; create_app()\n"
        "import cellquant.ai.status, cellquant.ai.providers\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
