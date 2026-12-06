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


def test_list_dir_route_gone(ungated):
    r = ungated.post("/api/v1/experiments/list-dir", json={})
    assert r.status_code in (404, 405)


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


def test_malformed_cookie_before_token_still_passes(gated):
    for cookie in (
        f'a={{"x":1}}; cq_lt={TOKEN}',
        f"a=b c; cq_lt={TOKEN}",
        f"junk; other=1; cq_lt={TOKEN}",
    ):
        r = gated.get("/api/v1/auth/me", headers={"Cookie": cookie})
        assert r.json() != REJECTION, cookie


def test_token_in_second_cookie_header_passes(gated):
    # Several Cookie headers are legal on HTTP/2; the token may be in any.
    from cellquant.api.launch_token import _presented_tokens

    scope = {
        "headers": [(b"cookie", b"a=b"), (b"cookie", f"cq_lt={TOKEN}".encode())],
        "query_string": b"",
    }
    assert _presented_tokens(scope) == [TOKEN]


def test_gate_401_carries_cors_headers_for_allowed_origin(gated):
    r = gated.get("/api/v1/auth/me", headers={"Origin": "http://tauri.localhost"})
    assert r.status_code == 401
    assert r.json() == REJECTION
    assert r.headers["access-control-allow-origin"] == "http://tauri.localhost"


def test_gate_401_has_no_cors_headers_for_unknown_origin(gated):
    r = gated.get("/api/v1/auth/me", headers={"Origin": "http://evil.example"})
    assert r.status_code == 401
    assert "access-control-allow-origin" not in r.headers


def _access_log_lines_for(app, path):
    """Serve ``app`` with uvicorn's own logging and return its access log."""
    import logging
    import socket
    import threading
    import time
    import urllib.error
    import urllib.request

    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    lines: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))
    capture = Capture()
    logging.getLogger("uvicorn.access").addHandler(capture)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 15
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10)
        except urllib.error.HTTPError:
            pass  # the route's own 401 is fine; only the log line matters
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        logging.getLogger("uvicorn.access").removeHandler(capture)
    return lines


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # uvicorn -> websockets.legacy
def test_token_never_reaches_the_access_log(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    lines = _access_log_lines_for(create_app(), f"/api/v1/auth/me?lt={TOKEN}&x=1")
    joined = "\n".join(lines)
    assert "/api/v1/auth/me" in joined  # the access log itself is kept
    assert "lt=***" in joined
    assert TOKEN not in joined
    assert "x=1" in joined


def test_every_response_varies_on_origin_so_a_cached_no_cors_copy_is_never_reused_for_cors():
    """The Video page's <img> loads a frame without an Origin header (no CORS headers in the answer);
    its preload then fetch()es the same URL with CORS. A cacheable answer without `Vary: Origin` is
    reused from the HTTP cache and fails CORS. Every answer, with or without Origin, varies on it,
    and CORS still answers for allowed origins (no duplicate Vary entry)."""
    from fastapi import FastAPI, Response

    from cellquant.api.middleware import setup_middleware

    app = FastAPI()
    setup_middleware(app)

    @app.get("/frame.png")
    def frame():
        return Response(b"png", media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    client = TestClient(app)
    plain = client.get("/frame.png")  # what <img> sends: no Origin
    assert "origin" in [v.strip().lower() for v in plain.headers.get("vary", "").split(",")]
    cors = client.get("/frame.png", headers={"Origin": "http://tauri.localhost"})
    assert cors.headers["access-control-allow-origin"] == "http://tauri.localhost"
    assert [v.strip().lower() for v in cors.headers["vary"].split(",")].count("origin") == 1


def test_the_video_frame_route_varies_on_origin(gated):
    r = gated.get("/api/v1/video/frame/nope/c/b/0", headers={HEADER: TOKEN})
    assert "origin" in [v.strip().lower() for v in r.headers.get("vary", "").split(",")]


def test_cors_exposes_headers_the_frontend_reads():
    """A cross-origin webview sees X-Vmin/X-Vmax and download names only if exposed."""
    from fastapi import FastAPI, Response

    from cellquant.api.middleware import setup_middleware

    app = FastAPI()
    setup_middleware(app)

    @app.get("/h")
    def h(response: Response):
        response.headers["X-Vmin"] = "0.1"
        response.headers["X-Vmax"] = "0.9"
        response.headers["Content-Disposition"] = 'attachment; filename="a b.csv"'
        return {}

    r = TestClient(app).get("/h", headers={"Origin": "http://tauri.localhost"})
    exposed = {x.strip().lower() for x in r.headers["access-control-expose-headers"].split(",")}
    assert {"x-vmin", "x-vmax", "content-disposition"} <= exposed


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_token_never_reaches_the_error_log_on_websocket_handshakes(tmp_path, monkeypatch):
    """uvicorn logs WebSocket handshakes (with the query string) on uvicorn.error."""
    import logging

    from cellquant.api.launch_token import install_launch_token

    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    install_launch_token(create_app())
    err_log = logging.getLogger("uvicorn.error")
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    cap = Capture()
    err_log.addHandler(cap)
    monkeypatch.setattr(err_log, "level", logging.INFO)
    try:
        err_log.info('%s - "WebSocket %s" [accepted]', "127.0.0.1:1", f"/api/v1/ws/abc?lt={TOKEN}")
        err_log.info("raw %s", TOKEN)
    finally:
        err_log.removeHandler(cap)
    joined = "\n".join(seen)
    assert TOKEN not in joined
    assert "lt=***" in joined

def test_an_app_made_later_with_another_token_has_that_token_redacted(tmp_path, monkeypatch):
    """The filter is installed once per logger; a second app (other token) must not leave it on the first."""
    import logging

    from cellquant.api.launch_token import install_launch_token

    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    for name in ("uvicorn.access", "uvicorn.error"):  # as in a fresh process
        monkeypatch.setattr(logging.getLogger(name), "filters", [])
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", "an-earlier-token-0123456789abcdef")
    install_launch_token(create_app())
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    install_launch_token(create_app())
    for name in ("uvicorn.access", "uvicorn.error"):
        record = logging.LogRecord(name, logging.INFO, __file__, 1, "raw %s", (TOKEN,), None)
        for f in logging.getLogger(name).filters:
            f.filter(record)
        assert TOKEN not in record.getMessage()


def test_launch_check_proves_the_token_without_receiving_it(gated):
    import hashlib
    import hmac

    nonce = "ab" * 32
    r = gated.get(f"/api/launch-check?nonce={nonce}")
    assert r.status_code == 200
    expected = hmac.new(TOKEN.encode(), nonce.encode(), hashlib.sha256).hexdigest()
    assert r.json() == {"proof": expected}
    assert TOKEN not in r.text


@pytest.mark.parametrize("query", ["", "?nonce=abc", "?nonce=" + "AB" * 32, "?nonce=" + "zz" * 32])
def test_launch_check_refuses_a_malformed_nonce(gated, query):
    assert gated.get("/api/launch-check" + query).status_code == 400
