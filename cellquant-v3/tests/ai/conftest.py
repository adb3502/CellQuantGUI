"""Shared fixtures for the AI assistant engine tests.

* ``ai_env`` points every shared and per-user folder at a temp dir whose path
  has a space, and removes every credential and provider switch from the
  environment, so nothing touches the real ``%ProgramData%\\CellQuant`` and no
  developer key leaks into a test.
* ``client`` is a ``TestClient`` for an engine started the way the desktop app
  starts it (launch-token gate on, token sent), entered as a context manager
  so the lifespan (database set-up) runs.
* ``auth_headers(client, username, role)`` creates the login if missing and
  returns its Bearer header.
"""
from __future__ import annotations

import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.auth import current, database
from cellquant.auth.auth import create_access_token

API = "/api/v1"
LAUNCH_TOKEN = "ai-test-launch-token-0123456789abcdef"
LAUNCH_HEADER = "X-CellQuant-Launch"

_CLEARED = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CELLQUANT_AI_PROVIDER",
    "CELLQUANT_AI_CLAUDE_CLI",
    "CELLQUANT_DB",
    "JWT_SECRET",
    "CELLQUANT_ADMIN_USER",
    "CELLQUANT_ADMIN_PASS",
)


@pytest.fixture
def ai_env(tmp_path, monkeypatch):
    root = tmp_path / "ai data dir"
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(root / "shared data"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(root / "local cache"))
    monkeypatch.setenv("CELLQUANT_LOG_DIR", str(root / "logs"))
    for var in _CLEARED:
        monkeypatch.delenv(var, raising=False)
    database._WAL_ENABLED.clear()
    return root


@pytest.fixture
def client(ai_env, monkeypatch):
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", LAUNCH_TOKEN)
    # install_launch_token() adds a redacting filter for *this* token to the
    # uvicorn loggers only if none is there yet; leaving ours behind would stop
    # a later test's engine from redacting its own token.
    uvicorn_logs = [logging.getLogger(n) for n in ("uvicorn.access", "uvicorn.error")]
    filters_before = [list(log.filters) for log in uvicorn_logs]
    try:
        with TestClient(create_app(), headers={LAUNCH_HEADER: LAUNCH_TOKEN}) as c:
            yield c
    finally:
        for log, before in zip(uvicorn_logs, filters_before):
            log.filters[:] = before
        current.set_current_login(None)


def auth_headers(client, username: str, role: str = "user") -> dict:
    """Bearer header for ``username``, creating the login if it is missing."""

    async def ensure():
        user = await database.get_user_by_username(username)
        if user is None:
            # Never signed in with a password here, so any hash will do.
            user = await database.create_user(username, f"{username}@localhost", "x", role)
        return user

    user = asyncio.run(ensure())
    return {"Authorization": f"Bearer {create_access_token(user.id, user.username, user.role)}"}


def user_id(username: str) -> int:
    return asyncio.run(database.get_user_by_username(username)).id


def activity_rows() -> list[dict]:
    rows = asyncio.run(database.list_activity(limit=1000))
    return [
        {"action": r.action, "resource": r.resource, "detail": json.loads(r.detail_json),
         "username": r.username}
        for r in rows
    ]


def last_activity_action() -> str:
    return activity_rows()[0]["action"]
