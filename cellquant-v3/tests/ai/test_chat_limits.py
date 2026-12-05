"""Fix round 2: concurrency, limits, the budget reservation ledger, the turn
timeout's usage, client disconnects, the consent-table migration, and the
rulings that apply re-validates and the router gates previews."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from cellquant.ai import loop
from cellquant.ai.config import LIMITS
from cellquant.ai.conversations import STORE
from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers import set_provider_for_test
from cellquant.ai.providers.base import ProviderCaps
from cellquant.ai.providers.fake import FakeProvider, FakeStep
from cellquant.ai.store import has_consent, reserve, settle, units_today
from cellquant.ai.types import Usage
from cellquant.api.schemas.ai import Change, Proposal
from cellquant.auth import database

from .conftest import API, auth_headers, user_id
from .test_chat_api import Chat, _start_in_thread, error, last_request_detail, proposals, set_settings

SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def chat(client):
    provider = FakeProvider([])
    set_provider_for_test(provider)
    yield Chat(client, provider)
    set_provider_for_test(None)
    STORE.clear()


# ── Item 1: one turn at a time ─────────────────────────────────────


def test_second_request_on_a_busy_conversation_is_refused(chat):
    cid = chat("one", script=[FakeStep(text="a")])[0]["conversation_id"]
    t, out, conv = _start_in_thread(chat, message="two", conversation_id=cid,
                                    script=[FakeStep(text="slow", delay_s=2)])
    r = chat.raw("three", conversation_id=cid)
    assert r.status_code == 409
    t.join(10)
    assert out["events"][-1]["stop"] == "end_turn"
    assert [type(t).__name__ for t in conv.transcript] == ["UserTurn", "AssistantTurn"] * 2


def test_second_turn_of_the_same_login_is_429(chat):
    t, out, conv = _start_in_thread(chat, message="x", script=[FakeStep(text="slow", delay_s=2)])
    r = chat.raw("another window")
    assert r.status_code == 429 and "already answering" in r.json()["detail"]
    t.join(10)
    assert chat("now", script=[FakeStep(text="ok")])[-1]["stop"] == "end_turn"


def test_a_failing_setup_step_does_not_leave_the_conversation_busy(chat, monkeypatch):
    cid = chat("one", script=[FakeStep(text="a")])[0]["conversation_id"]
    import cellquant.api.routers.ai as router

    async def boom(*a, **k):
        raise RuntimeError("database gone")

    with monkeypatch.context() as m:
        m.setattr(router, "load_settings", boom)
        with pytest.raises(RuntimeError):
            chat.raw("two", conversation_id=cid)
    assert STORE.get(user_id("alice"), cid).busy is False
    assert chat("three", conversation_id=cid, script=[FakeStep(text="b")])[-1]["stop"] == "end_turn"


def test_refused_turn_releases_and_forgets_a_new_conversation(chat):
    set_settings(chat, enabled=False)
    assert error(chat("x"))[0] == "disabled"
    assert [c for c in STORE._items.values()] == []


def test_conversations_per_login_are_capped(chat):
    for i in range(LIMITS.max_conversations_per_login + 3):
        chat(f"q{i}", script=[FakeStep(text="a")])
    mine = [c for (uid, _), c in STORE._items.items() if uid == user_id("alice")]
    assert len(mine) == LIMITS.max_conversations_per_login


def test_refused_request_of_another_login_keeps_my_conversation(chat):
    cid = chat("hi", script=[FakeStep(text="a")])[0]["conversation_id"]
    chat.login("bob", consent=False)
    assert error(chat("x", user="bob"))[0] == "consent_required"
    assert STORE.get(user_id("alice"), cid) is not None


# ── Item 2: per-step and per-turn caps ─────────────────────────────


def test_tool_calls_per_step_are_capped(chat):
    calls = [("get_current_screen", {})] * (LIMITS.max_tool_calls_per_step + 2)
    chat("x", script=[FakeStep(tool_calls=calls), FakeStep(text="ok")])
    results = chat.provider.requests[1].transcript[-1].tool_results
    assert len(results) == len(calls)
    assert [r.is_error for r in results].count(True) == 2
    assert "at most" in results[-1].content


def test_previews_per_turn_are_capped(chat, project):
    args = {"condition": "ctrl", "base_name": "A1"}
    n = LIMITS.max_previews_per_turn + 1
    chat("look", session_id=project.id, script=[FakeStep(tool_calls=[("get_image_preview", args)] * n),
                                                FakeStep(text="ok")])
    results = chat.provider.requests[1].transcript[-1].tool_results
    assert sum(len(r.images) for r in results) == LIMITS.max_previews_per_turn
    assert "previews" in results[-1].content and not results[-1].images


# ── Item 2: reserve-then-settle ledger ─────────────────────────────


def test_reservation_blocks_parallel_admission(ai_env):
    rid = asyncio.run(reserve(1, budget=10_000, units=6_000))
    assert rid is not None
    # Nothing spent yet, but a step in flight holds the rest of the budget.
    assert asyncio.run(reserve(1, budget=6_000, units=100)) is None
    assert asyncio.run(settle(rid, 1, "a", Usage(700, 0))) == 700
    assert asyncio.run(reserve(1, budget=6_000, units=100)) is not None


def test_stale_reservations_expire(ai_env, monkeypatch):
    rid = asyncio.run(reserve(1, budget=10_000, units=20_000))
    assert asyncio.run(reserve(1, budget=10_000, units=1)) is None
    monkeypatch.setattr(time, "time", lambda real=time.time: real() + LIMITS.reservation_ttl_s + 5)
    assert asyncio.run(reserve(1, budget=10_000, units=1)) is not None
    assert rid


WORKER = textwrap.dedent("""
    import asyncio, sys, time
    from cellquant.ai.store import reserve, settle
    from cellquant.ai.types import Usage

    async def main():
        steps = 0
        while True:
            rid = await reserve(1, budget={budget}, units={reserve_units})
            if rid is None:
                break
            time.sleep(0.01)  # the step "runs" while other engines try to start theirs
            await settle(rid, 1, "shared", Usage({step_cost}, 0))
            steps += 1
        print(steps)

    asyncio.run(main())
""")


def test_overshoot_across_engines_is_at_most_one_step_per_running_turn(ai_env, tmp_path):
    """Four engines, each running one turn at a time against one budget."""
    budget, step_cost, engines = 10_000, 700, 4
    script = tmp_path / "engine.py"
    script.write_text(WORKER.format(budget=budget, reserve_units=1_000, step_cost=step_cost), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    procs = [subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, text=True)
             for _ in range(engines)]
    for p in procs:
        p.communicate(timeout=240)
        assert p.returncode == 0
    used = asyncio.run(units_today(1))
    assert budget <= used <= budget + engines * step_cost


def test_budget_gate_counts_steps_in_flight_elsewhere(chat):
    set_settings(chat, daily_budget=10_000)
    chat.login("alice")
    asyncio.run(reserve(user_id("alice"), budget=10_000, units=10_000))  # another engine's step
    assert error(chat("x", script=[FakeStep(text="no")]))[0] == "budget"
    assert chat.provider.requests == []


# ── Item 3: the turn timeout keeps the step's usage ────────────────


def test_turn_timeout_records_the_in_flight_step(chat, monkeypatch):
    monkeypatch.setattr(loop, "TURN_TIMEOUT_S", 0.5)
    start = time.monotonic()
    ev = chat("x", script=[FakeStep(delay_s=30, failure_usage=Usage(400, 30))])
    assert error(ev) == ("timeout", MESSAGES["timeout"]) and time.monotonic() - start < 5
    assert asyncio.run(units_today(user_id("alice"))) == 430
    d = last_request_detail()
    assert (d["input_tokens"], d["output_tokens"], d["outcome"]) == (400, 30, "error:timeout")
    assert "cancelled" not in [e.get("stop") for e in ev]


def test_turn_timeout_hard_cancels_a_provider_that_ignores_cancel(chat, monkeypatch):
    class Deaf(FakeProvider):
        async def step(self, req, on_event, cancel):
            return await super().step(req, on_event, asyncio.Event())

    deaf = Deaf([FakeStep(delay_s=60)])
    set_provider_for_test(deaf)
    monkeypatch.setattr(loop, "TURN_TIMEOUT_S", 0.3)
    monkeypatch.setattr(loop, "CANCEL_GRACE_S", 0.3)
    start = time.monotonic()
    ev = chat("x")
    assert error(ev)[0] == "timeout" and time.monotonic() - start < 5
    assert last_request_detail()["outcome"] == "error:timeout"


# ── Item 6 (iv): the window goes away mid-answer ───────────────────


async def _post_then_disconnect(app, path: str, body: dict, headers: dict) -> list[bytes]:
    """Drive the ASGI app directly: the client goes away after the first chunk.
    (TestClient never reports a disconnect to the app.)"""
    payload = json.dumps(body).encode()
    first_chunk = asyncio.Event()
    sent: list[bytes] = []
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await first_chunk.wait()
        await asyncio.sleep(0.5)  # the model step is under way when the window closes
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            sent.append(message["body"])
            first_chunk.set()

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 80),
             "headers": [(k.lower().encode(), v.encode()) for k, v in
                         {**headers, "content-type": "application/json",
                          "content-length": str(len(payload))}.items()]}
    await asyncio.wait_for(app(scope, receive, send), 20)
    return sent


def test_client_disconnect_stops_the_turn_and_records_usage(chat):
    from .conftest import LAUNCH_HEADER, LAUNCH_TOKEN

    chat.provider.script = [FakeStep(text="never", delay_s=30, failure_usage=Usage(250, 0))]
    headers = {**chat.login("alice"), LAUNCH_HEADER: LAUNCH_TOKEN}
    start = time.monotonic()

    async def run():
        sent = await _post_then_disconnect(chat.client.app, f"{API}/ai/chat", {"message": "x"}, headers)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and any(c.busy for c in STORE._items.values()):
            await asyncio.sleep(0.05)  # the turn runs on, in its own task, until it has stopped
        return sent

    sent = asyncio.run(run())
    assert json.loads(sent[0].splitlines()[0])["type"] == "start"
    assert time.monotonic() - start < 10 and not any(c.busy for c in STORE._items.values())
    assert last_request_detail()["outcome"] == "cancelled"
    assert asyncio.run(units_today(user_id("alice"))) == 250


# ── Item 6 (i, ii): apply re-validates against the current state ───


def _stored_proposal(chat, project, change: Change) -> str:
    cid = chat("x", session_id=project.id, script=[FakeStep(text="ok")])[0]["conversation_id"]
    p = Proposal(id="p" * 32, kind="settings", title="t", reason="r", session_id=project.id, changes=[change])
    STORE.get(user_id("alice"), cid).proposals[p.id] = p
    return p.id


def test_apply_revalidates_stored_values(chat, project):
    bad = Change(param_id="segmentation.flow_threshold", label="Flow threshold", unit="", from_value=0.4,
                 to_value=50)
    pid = _stored_proposal(chat, project, bad)
    r = chat.client.post(f"{API}/ai/proposals/{pid}/apply", headers=chat.login("alice"), json={
        "session_id": project.id, "current": [{"param_id": "segmentation.flow_threshold", "value": 0.4}]})
    assert r.status_code == 422 and "between 0 and 3" in r.json()["detail"]


def test_apply_refuses_a_condition_that_is_gone(chat, project):
    change = Change(param_id="segmentation.override.min_size", label="Min Size", unit="px²", condition="ctrl",
                    from_value=None, to_value=30)
    pid = _stored_proposal(chat, project, change)
    del project.conditions["ctrl"]
    r = chat.client.post(f"{API}/ai/proposals/{pid}/apply", headers=chat.login("alice"), json={
        "session_id": project.id,
        "current": [{"param_id": "segmentation.override.min_size", "condition": "ctrl", "value": None}]})
    assert r.status_code == 409 and r.json()["detail"] == MESSAGES["other_experiment"]


# ── Item 6 (iii): the router wires the preview switches ────────────


def test_router_honours_the_admin_preview_switch(chat, project):
    chat.login("alice")
    set_settings(chat, previews_enabled=False)
    chat("look", session_id=project.id, script=[
        FakeStep(tool_calls=[("get_image_preview", {"condition": "ctrl", "base_name": "A1"})]),
        FakeStep(text="ok")])
    r = chat.provider.requests[1].transcript[-1].tool_results[0]
    assert r.images == [] and "turned image previews off" in r.content
    assert "image_previews" not in last_request_detail()["data_categories"]


def test_router_honours_the_providers_image_support(chat, project):
    chat.provider.caps = ProviderCaps(streaming=True, images=False, native_tools=True, prompt_cache=True,
                                      refusal=True)
    chat("look", session_id=project.id, script=[
        FakeStep(tool_calls=[("get_image_preview", {"condition": "ctrl", "base_name": "A1"})]),
        FakeStep(text="ok")])
    r = chat.provider.requests[1].transcript[-1].tool_results[0]
    assert r.images == [] and "not available" in r.content


# ── Migration from the batch-A consent table ───────────────────────


def test_consent_table_from_an_older_engine_is_migrated(ai_env):
    from cellquant import paths

    db = sqlite3.connect(paths.db_path())
    db.execute("CREATE TABLE ai_consent (user_id INTEGER NOT NULL, notice_version INTEGER NOT NULL, "
               "accepted_at TEXT NOT NULL, PRIMARY KEY (user_id, notice_version))")
    db.execute("INSERT INTO ai_consent VALUES (1, 1, '2026-12-01T00:00:00')")
    db.commit()
    db.close()
    database._WAL_ENABLED.clear()

    async def run():
        from cellquant.ai.store import init_ai_db

        await asyncio.gather(init_ai_db(), init_ai_db())  # two engines starting together
        return await has_consent(1, 1), await has_consent(1, 1, needs_previews=True)

    assert asyncio.run(run()) == (True, False)
