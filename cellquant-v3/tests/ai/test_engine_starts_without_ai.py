"""The assistant is optional: a broken ``cellquant.ai`` never stops the engine (review I-AI1).

An import error, a bad knowledge-base file or an assistant database that
cannot be opened leaves every other route working, and ``/ai/status`` says
"unavailable" with a plain reason.

The import failures run in a fresh interpreter, so this test process's
loaded modules are never replaced.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from .conftest import API, LAUNCH_HEADER, LAUNCH_TOKEN, auth_headers

SRC = Path(__file__).resolve().parents[2] / "src"

_CHILD = textwrap.dedent("""
    import json, sys
    BREAK = sys.argv[1]
    if BREAK == "import":
        sys.modules["cellquant.api.routers.ai"] = None  # importing it raises ImportError
    elif BREAK == "kb":
        import cellquant.ai.kb as kb
        def broken():
            raise ValueError("params.toml: invalid TOML")
        kb.load_kb = broken

    import asyncio
    from fastapi.testclient import TestClient
    from cellquant.api.app import create_app
    from cellquant.auth import database
    from cellquant.auth.auth import create_access_token

    with TestClient(create_app(), headers={"X-CellQuant-Launch": sys.argv[2]}) as c:
        user = asyncio.run(database.create_user("zoe", "zoe@localhost", "x", "user"))
        h = {"Authorization": "Bearer " + create_access_token(user.id, user.username, user.role)}
        out = {
            "health": c.get("/api/health").status_code,
            "paths": sorted({r.path for r in c.app.routes if hasattr(r, "path")}),
            "status_code": c.get("/api/v1/ai/status", headers=h).status_code,
            "status": c.get("/api/v1/ai/status", headers=h).json(),
            "chat": c.post("/api/v1/ai/chat", headers=h, json={}).status_code,
            "experiments": c.get("/api/v1/projects", headers=h).status_code,
        }
    print("RESULT " + json.dumps(out))
""")


def _child(ai_env, how: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CELLQUANT_AI"))}
    env.update(PYTHONPATH=str(SRC), CELLQUANT_LAUNCH_TOKEN=LAUNCH_TOKEN,
               CELLQUANT_DATA_DIR=str(ai_env / "shared data"), CELLQUANT_CACHE_DIR=str(ai_env / "local cache"),
               CELLQUANT_LOG_DIR=str(ai_env / "logs"), PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "-c", _CHILD, how, LAUNCH_TOKEN], env=env, cwd=str(ai_env.parent),
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT "))
    return json.loads(line[len("RESULT "):])


@pytest.mark.parametrize("how, words", [
    ("import", "a part of the assistant is missing"),
    ("kb", "its files could not be read"),
])
def test_the_engine_starts_when_the_assistant_cannot_load(ai_env, how, words):
    out = _child(ai_env, how)
    assert out["health"] == 200
    assert out["experiments"] == 200  # an ordinary authenticated route still answers
    assert any(p.startswith(f"{API}/segmentation") for p in out["paths"])
    assert any(p.startswith(f"{API}/editor") for p in out["paths"])
    assert out["status_code"] == 200
    status = out["status"]
    assert status["available"] is False and status["enabled"] is False
    assert words in status["reason"] and "The rest of CellQuant works" in status["reason"]
    assert "Traceback" not in status["reason"] and "\\" not in status["reason"]
    assert out["chat"] == 503  # every other assistant path says unavailable, never 500


def test_a_database_error_leaves_the_engine_up_and_says_why(client, monkeypatch):
    from cellquant.ai import store
    from cellquant.api.routers import ai as ai_router

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    async def init_fails():
        locked()

    monkeypatch.setattr(store, "init_ai_db", init_fails)
    # The lifespan ran already for ``client``; start a second engine with the failing init.
    from fastapi.testclient import TestClient

    from cellquant.api.app import create_app

    with TestClient(create_app(), headers={LAUNCH_HEADER: LAUNCH_TOKEN}) as c:
        assert c.get("/api/health").status_code == 200
        h = auth_headers(c, "zoe")
        monkeypatch.setattr(ai_router, "compute_status", lambda user: (_ for _ in ()).throw(
            sqlite3.OperationalError("database is locked")))
        r = c.get(f"{API}/ai/status", headers=h)
        assert r.status_code == 200
        body = r.json()
        assert body["available"] is False and "its database could not be opened" in body["reason"]
