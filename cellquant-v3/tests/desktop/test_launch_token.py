"""Per-launch token gate on the engine, and removal of the picker agent."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cellquant.api.app import create_app

TOKEN = "t0ken-with-enough-entropy-1234567890"
HEADER = "X-CellQuant-Launch"
REJECTION = {"detail": "launch token required"}
SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def gated(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    return TestClient(create_app())


@pytest.fixture
def ungated(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.delenv("CELLQUANT_LAUNCH_TOKEN", raising=False)
    return TestClient(create_app())


def test_health_open_without_token(gated):
    assert gated.get("/api/health").status_code == 200


def test_api_rejected_without_token(gated):
    r = gated.post("/api/v1/auth/login", json={"username": "a", "password": "b"})
    assert r.status_code == 401
    assert r.json() == REJECTION


def test_token_in_header_is_accepted(gated):
    r = gated.get("/api/v1/auth/me", headers={HEADER: TOKEN})
    assert r.json() != REJECTION  # the route's own "Not authenticated" 401 is fine


def test_token_in_query_is_accepted(gated):
    r = gated.get("/api/v1/auth/me", params={"lt": TOKEN})
    assert r.json() != REJECTION


def test_token_in_cookie_is_accepted(gated):
    gated.cookies.set("cq_lt", TOKEN)
    r = gated.get("/api/v1/auth/me")
    assert r.json() != REJECTION


def test_wrong_token_rejected(gated):
    r = gated.get("/api/v1/auth/me", headers={HEADER: "x"})
    assert r.status_code == 401
    assert r.json() == REJECTION


def test_cors_preflight_is_not_gated(gated):
    r = gated.options(
        "/api/v1/auth/login",
        headers={
            "Origin": "http://tauri.localhost",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": HEADER.lower(),
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://tauri.localhost"


def test_cors_rejects_unknown_origin(gated):
    r = gated.options(
        "/api/v1/auth/login",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in r.headers


def test_websocket_rejected_without_token(gated):
    with pytest.raises(WebSocketDisconnect) as e:
        with gated.websocket_connect("/api/v1/ws/abc"):
            pass
    assert e.value.code == 4401


def test_websocket_with_token_passes_the_gate(gated):
    # The handshake is accepted: entering the context does not raise.
    with gated.websocket_connect(f"/api/v1/ws/abc?lt={TOKEN}"):
        pass


def test_no_env_means_no_gate(ungated):
    r = ungated.get("/api/v1/auth/me")
    assert r.json() != REJECTION


def test_picker_routes_gone(ungated):
    assert ungated.post("/api/v1/experiments/browse").status_code in (404, 405)
    assert ungated.post("/api/v1/experiments/picker-register", json={}).status_code in (404, 405)


def test_list_dir_still_present(ungated):
    assert ungated.post("/api/v1/experiments/list-dir", json={}).status_code != 404


def test_no_hardcoded_checkout_paths():
    hits = [
        p for p in SRC.rglob("*.py")
        if "D:\\Users\\adb" in p.read_text(encoding="utf-8")
    ]
    assert hits == []


def test_no_hardcoded_checkout_paths_in_frontend():
    frontend = SRC.parent / "frontend" / "src"
    pattern = re.compile(r"Users\\+adb")
    hits = [
        p for p in frontend.rglob("*")
        if p.is_file() and p.suffix in {".ts", ".svelte", ".js"}
        and pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert hits == []
