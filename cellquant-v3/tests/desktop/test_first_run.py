"""First-run admin setup, database import, remember-me and the current login."""
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.auth import auth, current, database
from cellquant.auth.auth import hash_password

BASE = "/api/v1/auth"
TOKEN = "t0ken-with-enough-entropy-1234567890"
HEADER = "X-CellQuant-Launch"
CANNOT_OPEN = "That file could not be opened."
NOT_CELLQUANT = "That file is not a CellQuant database."
NO_USERS = "That database has no user accounts."
FORBIDDEN = 'Import is only available from the CellQuant desktop app or the "cellquant import-db" command.'

ADMIN = {"username": "admin", "email": "admin@example.com", "password": "correct-horse"}
SRC = str(Path(__file__).resolve().parents[2] / "src")


def _fresh_engine(tmp_path, monkeypatch, gated):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        monkeypatch.delenv(var, raising=False)
    if gated:
        monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    else:
        monkeypatch.delenv("CELLQUANT_LAUNCH_TOKEN", raising=False)
    database._WAL_ENABLED.clear()
    current.set_current_login(None)
    return TestClient(create_app(), headers={HEADER: TOKEN} if gated else {})


@pytest.fixture
def client(tmp_path, monkeypatch):
    """An engine started by the desktop app: launch-token gate on, token sent."""
    with _fresh_engine(tmp_path, monkeypatch, gated=True) as c:
        yield c
    current.set_current_login(None)


@pytest.fixture
def ungated_client(tmp_path, monkeypatch):
    """An engine started by hand: no launch-token gate."""
    with _fresh_engine(tmp_path, monkeypatch, gated=False) as c:
        yield c
    current.set_current_login(None)


def _make_old_db(path: Path, *, with_optional=True):
    con = sqlite3.connect(path)
    if with_optional:
        con.executescript(database.SCHEMA_SQL)
    else:  # an older schema: no email/role/last_login/is_active, no activity table
        con.executescript(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, hashed_password TEXT);"
            "CREATE TABLE projects (id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT);"
        )
    now = "2026-01-01T00:00:00+00:00"
    if with_optional:
        con.execute("INSERT INTO users VALUES (5,'alice','alice@lab.org',?, 'admin',?,NULL,1)",
                    (hash_password("alice-pass"), now))
        con.execute("INSERT INTO users VALUES (9,'bob','bob@lab.org',?, 'user',?,NULL,1)",
                    (hash_password("bob-pass"), now))
        con.execute("INSERT INTO projects VALUES (3,9,'bobs project','d','/data/x','{}',?,?)", (now, now))
        for i in range(3):
            con.execute(
                "INSERT INTO activity_log (user_id, username, action, timestamp) VALUES (9,'bob','login',?)",
                (now,))
    else:
        con.execute("INSERT INTO users VALUES (5,'alice',?)", (hash_password("alice-pass"),))
        con.execute("INSERT INTO projects VALUES (3,5,'old project')")
    con.commit()
    con.close()
    return path


@pytest.fixture
def old_db(tmp_path):
    (tmp_path / "old dir").mkdir()  # a space in the path, as on real machines
    return _make_old_db(tmp_path / "old dir" / "cellquant.db")


def _login(client, user="alice", password="alice-pass", **extra):
    return client.post(f"{BASE}/login", json={"username": user, "password": password, **extra})


# ── setup ──────────────────────────────────────────────────────────


def test_setup_status_true_on_empty_db(client):
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": True}


def test_setup_creates_admin_then_closes(client):
    r = client.post(f"{BASE}/setup", json=ADMIN)
    assert r.status_code == 200 and r.json()["role"] == "admin"
    assert r.json()["username"] == "admin" and r.json()["access_token"]
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": False}
    assert client.post(f"{BASE}/setup", json=ADMIN).status_code == 409
    assert _login(client, "admin", "correct-horse").status_code == 200


def test_setup_token_authenticates(client):
    token = client.post(f"{BASE}/setup", json=ADMIN).json()["access_token"]
    r = client.get(f"{BASE}/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.json()["role"] == "admin"


def test_setup_rejects_short_password(client):
    r = client.post(f"{BASE}/setup", json={**ADMIN, "password": "short"})
    assert r.status_code == 422
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": True}


def test_setup_status_needs_no_auth(client):
    assert client.get(f"{BASE}/setup-status").status_code == 200


# ── import-db ──────────────────────────────────────────────────────


def test_import_db_copies_users_projects_activity(client, old_db):
    r = client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert r.json() == {"users": 2, "projects": 1, "activity": 3}
    assert _login(client).status_code == 200
    assert _login(client, "bob", "bob-pass").status_code == 200
    assert _login(client, "bob", "wrong").status_code == 401
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": False}


def test_import_db_preserves_ids_and_references(client, old_db):
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    con = sqlite3.connect(database.get_db_path())
    try:
        assert con.execute("SELECT id FROM users WHERE username='bob'").fetchone() == (9,)
        assert con.execute("SELECT user_id FROM projects WHERE id=3").fetchone() == (9,)
        assert con.execute("SELECT COUNT(*) FROM activity_log WHERE user_id=9 AND username='bob'"
                           ).fetchone()[0] == 3
    finally:
        con.close()


def test_import_db_leaves_source_untouched(client, old_db):
    before = old_db.read_bytes()
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert old_db.read_bytes() == before


def test_import_db_older_schema_uses_defaults(client, tmp_path):
    old = _make_old_db(tmp_path / "legacy.db", with_optional=False)
    r = client.post(f"{BASE}/import-db", json={"path": str(old)})
    assert r.status_code == 200 and r.json() == {"users": 1, "projects": 1, "activity": 0}
    assert _login(client).status_code == 200
    con = sqlite3.connect(database.get_db_path())
    try:
        assert con.execute("SELECT email, role, is_active FROM users").fetchone() == (
            "alice@localhost", "user", 1)
    finally:
        con.close()


def test_import_db_refused_when_users_exist(client, old_db):
    client.post(f"{BASE}/setup", json=ADMIN)
    r = client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert r.status_code == 409
    assert _login(client).status_code == 401  # nothing was imported


def test_import_db_rejects_non_sqlite(client, tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_text("this is not a database " * 50)
    r = client.post(f"{BASE}/import-db", json={"path": str(junk)})
    assert r.status_code == 400 and r.json()["detail"] == NOT_CELLQUANT
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": True}


def test_import_db_rejects_missing_file(client, tmp_path):
    r = client.post(f"{BASE}/import-db", json={"path": str(tmp_path / "nope.db")})
    assert r.status_code == 400 and r.json()["detail"] == CANNOT_OPEN


def test_import_db_rejects_no_users_table(client, tmp_path):
    p = tmp_path / "other.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    con.close()
    r = client.post(f"{BASE}/import-db", json={"path": str(p)})
    assert r.status_code == 400 and r.json()["detail"] == NOT_CELLQUANT


def test_import_db_rejects_zero_users(client, tmp_path):
    p = tmp_path / "empty.db"
    con = sqlite3.connect(p)
    con.executescript(database.SCHEMA_SQL)
    con.close()
    r = client.post(f"{BASE}/import-db", json={"path": str(p)})
    assert r.status_code == 400 and r.json()["detail"] == NO_USERS


def test_failed_import_changes_nothing(client, tmp_path):
    """A row the live schema rejects rolls the whole import back."""
    p = tmp_path / "bad.db"
    con = sqlite3.connect(p)
    con.executescript(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, hashed_password TEXT);"
        "INSERT INTO users VALUES (1,'a','h1'); INSERT INTO users VALUES (2,'a','h2');"  # duplicate name
    )
    con.commit()
    con.close()
    assert client.post(f"{BASE}/import-db", json={"path": str(p)}).status_code == 400
    assert client.get(f"{BASE}/setup-status").json() == {"needs_setup": True}


def test_import_db_forbidden_without_launch_gate(ungated_client, old_db):
    r = ungated_client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert r.status_code == 403 and r.json()["detail"] == FORBIDDEN
    assert ungated_client.get(f"{BASE}/setup-status").json() == {"needs_setup": True}


def test_import_db_needs_the_token_when_gated(client, old_db):
    r = client.post(f"{BASE}/import-db", json={"path": str(old_db)}, headers={HEADER: "wrong"})
    assert r.status_code == 401


def test_import_db_errors_never_echo_the_path(client, tmp_path):
    secret_dir = tmp_path / "very secret dir"
    secret_dir.mkdir()
    junk = secret_dir / "junk.db"
    junk.write_text("not sqlite " * 50)
    nolog = secret_dir / "other.db"
    con = sqlite3.connect(nolog)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    con.close()
    for path in (junk, nolog, secret_dir / "missing.db", secret_dir):
        r = client.post(f"{BASE}/import-db", json={"path": str(path)})
        assert r.status_code == 400
        body = r.text
        assert "very secret dir" not in body and path.name not in body
        assert "sqlite" not in body.lower() and "[Errno" not in body


def test_import_db_directory_path_is_cannot_open(client, tmp_path):
    r = client.post(f"{BASE}/import-db", json={"path": str(tmp_path)})
    assert r.status_code == 400 and r.json()["detail"] == CANNOT_OPEN


# ── CLI ────────────────────────────────────────────────────────────


def _cli(args, data_dir):
    env = {**os.environ, "PYTHONPATH": SRC, "CELLQUANT_DATA_DIR": str(data_dir)}
    for var in ("CELLQUANT_DB", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        env.pop(var, None)
    return subprocess.run([sys.executable, "-m", "cellquant.cli", *args], env=env,
                          capture_output=True, text=True, timeout=120)


def test_cli_import_db_prints_counts(tmp_path, old_db):
    r = _cli(["import-db", str(old_db)], tmp_path / "cli data")
    assert r.returncode == 0, r.stderr
    assert "2 user(s)" in r.stdout and "1 project(s)" in r.stdout and "3 activity" in r.stdout


def test_cli_import_db_failure_exit_code(tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_text("nope" * 100)
    r = _cli(["import-db", str(junk)], tmp_path / "cli data")
    assert r.returncode == 1 and r.stderr.strip()


def test_cli_import_db_refused_when_users_exist(tmp_path, old_db):
    data = tmp_path / "cli data"
    assert _cli(["import-db", str(old_db)], data).returncode == 0
    r = _cli(["import-db", str(old_db)], data)
    assert r.returncode == 1 and "already" in r.stderr


# ── remember-me ────────────────────────────────────────────────────


def test_remember_extends_expiry(client, old_db):
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    short = auth.decode_access_token(_login(client).json()["access_token"])
    long = auth.decode_access_token(_login(client, remember=True).json()["access_token"])
    assert long["exp"] - short["exp"] > 29 * 86400 - 480 * 60
    assert long["exp"] - short["exp"] < 30 * 86400


def test_login_sets_no_cookie_even_when_remembered(client, old_db):
    # A persisted cookie would outlive the app on a shared Windows account.
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert "set-cookie" not in _login(client, remember=True).headers
    assert "set-cookie" not in _login(client).headers


def test_setup_sets_no_cookie(client):
    assert "set-cookie" not in client.post(f"{BASE}/setup", json=ADMIN).headers


def test_a_cookie_alone_does_not_authenticate(client):
    token = client.post(f"{BASE}/setup", json=ADMIN).json()["access_token"]
    client.cookies.clear()
    assert client.get(f"{BASE}/me", cookies={"cellquant_token": token}).status_code == 401
    assert client.get(f"{BASE}/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200


# ── current login ──────────────────────────────────────────────────


def test_current_login_defaults_to_unknown():
    current.set_current_login(None)
    assert current.get_current_login() == "unknown"


def test_current_login_tracks_login_and_logout(client, old_db):
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    assert current.get_current_login() == "unknown"
    token = _login(client).json()["access_token"]
    assert current.get_current_login() == "alice"
    r = client.post(f"{BASE}/logout", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert current.get_current_login() == "unknown"


def test_failed_login_does_not_set_current_login(client, old_db):
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    _login(client, password="wrong")
    assert current.get_current_login() == "unknown"


def test_setup_sets_current_login(client):
    client.post(f"{BASE}/setup", json=ADMIN)
    assert current.get_current_login() == "admin"


# ── two engines at once ────────────────────────────────────────────

_RACER = """
import os, sys, time
from fastapi.testclient import TestClient
from cellquant.api.app import create_app

mode, arg, start_at = sys.argv[1], sys.argv[2], float(sys.argv[3])
with TestClient(create_app(), headers={"X-CellQuant-Launch": os.environ["CELLQUANT_LAUNCH_TOKEN"]}) as c:
    while time.time() < start_at:
        time.sleep(0.001)
    if mode == "setup":
        r = c.post("/api/v1/auth/setup", json={"username": arg, "email": arg + "@example.com",
                                               "password": "correct-horse"})
    else:
        r = c.post("/api/v1/auth/import-db", json={"path": arg})
    print(r.status_code)
"""


def _race(mode, args, data_dir):
    env = {**os.environ, "PYTHONPATH": SRC, "CELLQUANT_DATA_DIR": str(data_dir)}
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        env.pop(var, None)
    env["CELLQUANT_LAUNCH_TOKEN"] = TOKEN
    start_at = time.time() + 12  # generous: lets both engines finish starting up first
    procs = [
        subprocess.Popen([sys.executable, "-c", _RACER, mode, a, str(start_at)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for a in args
    ]
    results = [p.communicate(timeout=180) for p in procs]
    for p, (_, err) in zip(procs, results):
        assert p.returncode == 0, err
    return sorted(int(out.strip()) for out, _ in results)


def test_concurrent_setup_exactly_one_wins(tmp_path, monkeypatch):
    data = tmp_path / "data dir"
    assert _race("setup", ["first", "second"], data) == [200, 409]
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(data))
    database._WAL_ENABLED.clear()
    con = sqlite3.connect(data / "cellquant.db")
    try:
        assert con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
    finally:
        con.close()


def test_concurrent_import_exactly_one_wins(tmp_path, old_db):
    data = tmp_path / "data dir"
    assert _race("import", [str(old_db), str(old_db)], data) == [200, 409]
    con = sqlite3.connect(data / "cellquant.db")
    try:
        assert con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(*) FROM activity_log").fetchone()[0] == 3
    finally:
        con.close()


def test_restored_token_records_the_current_login(client, old_db):
    """'Stay signed in' / engine restart: /auth/me alone must name the login."""
    client.post(f"{BASE}/import-db", json={"path": str(old_db)})
    token = _login(client).json()["access_token"]
    current.set_current_login(None)  # a restarted engine has no login
    r = client.get(f"{BASE}/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert current.get_current_login() == "alice"
