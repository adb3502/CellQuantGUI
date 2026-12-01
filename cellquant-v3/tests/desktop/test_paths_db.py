"""Shared data dir, WAL database and file-backed JWT secret."""
import asyncio
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from cellquant import paths
from cellquant.auth import auth, database
from cellquant.auth.database import count_activity, init_db, list_users


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    data = tmp_path / "data dir"  # a space, as on real Windows paths
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(data))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS",
                "CELLQUANT_LOG_DIR", "CELLPOSE_LOCAL_MODELS_PATH"):
        monkeypatch.delenv(var, raising=False)
    database._WAL_ENABLED.clear()
    return data


def test_data_dir_env_override_and_created(tmp_env):
    assert paths.data_dir() == tmp_env and tmp_env.is_dir()


def test_db_path_defaults_inside_data_dir(tmp_env):
    assert paths.db_path() == tmp_env / "cellquant.db"


def test_db_env_override_wins(tmp_env, monkeypatch, tmp_path):
    monkeypatch.setenv("CELLQUANT_DB", str(tmp_path / "other.db"))
    assert paths.db_path() == tmp_path / "other.db"


def test_other_paths_inside_data_dir(tmp_env):
    assert paths.jwt_secret_path() == tmp_env / "jwt.secret"
    assert paths.gpu_lock_path() == tmp_env / "gpu.lock"
    assert paths.gpu_holder_path() == tmp_env / "gpu.holder.json"
    assert paths.models_dir() == tmp_env / "models" and paths.models_dir().is_dir()


def test_models_dir_env_override_wins(tmp_env, monkeypatch, tmp_path):
    target = tmp_path / "install dir" / "models"
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(target))
    assert paths.models_dir() == target and target.is_dir()


def test_logs_dir_env_override_wins(tmp_env, monkeypatch, tmp_path):
    target = tmp_path / "my logs"
    monkeypatch.setenv("CELLQUANT_LOG_DIR", str(target))
    assert paths.logs_dir() == target and target.is_dir()


def test_logs_dir_is_per_user_not_in_shared_data_dir(tmp_env, monkeypatch, tmp_path):
    monkeypatch.delenv("CELLQUANT_LOG_DIR", raising=False)
    local = tmp_path / "Saini Lab" / "Local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(paths.sys, "platform", "win32")
    got = paths.logs_dir()
    assert got == local / "CellQuant" / "logs" and got.is_dir()
    assert tmp_env not in got.parents


def test_logs_dir_default_off_windows(tmp_env, monkeypatch, tmp_path):
    monkeypatch.delenv("CELLQUANT_LOG_DIR", raising=False)
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.logs_dir() == tmp_path / ".cellquant" / "logs"


def test_secret_created_once_and_stable(tmp_env):
    a = auth.get_secret_key()
    b = auth.get_secret_key()
    assert a == b and len(a) == 64
    assert paths.jwt_secret_path().read_text().strip() == a


def test_secret_env_wins_and_writes_no_file(tmp_env, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "from-env")
    assert auth.get_secret_key() == "from-env"
    assert not paths.jwt_secret_path().exists()


def test_token_roundtrip_uses_file_secret(tmp_env):
    token = auth.create_access_token(7, "ann", "user")
    assert auth.decode_access_token(token)["sub"] == "7"


def test_no_default_admin_seed(tmp_env):
    run(init_db())
    assert len(run(list_users())) == 0


def test_env_admin_seed_still_works(tmp_env, monkeypatch):
    monkeypatch.setenv("CELLQUANT_ADMIN_USER", "root")
    monkeypatch.setenv("CELLQUANT_ADMIN_PASS", "s3cret")
    run(init_db())
    users = run(list_users())
    assert [(u.username, u.role) for u in users] == [("root", "admin")]


def test_wal_enabled(tmp_env):
    run(init_db())
    con = sqlite3.connect(paths.db_path())
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        con.close()


_WRITER = """
import asyncio
from cellquant.auth.database import log_activity

async def main():
    for i in range(200):
        await log_activity(1, "u", "test", detail={"i": i})

asyncio.run(main())
"""


def test_two_processes_write_concurrently(tmp_env):
    run(init_db())
    src = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for _ in range(2)
    ]
    for p in procs:
        p.communicate(timeout=120)
    assert all(p.returncode == 0 for p in procs)
    assert run(count_activity()) == 400


def _spawn(code, tmp_env, extra_env=None, n=2):
    src = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src, **(extra_env or {})}
    procs = [
        subprocess.Popen([sys.executable, "-c", code], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(n)
    ]
    outs = [p.communicate(timeout=120) for p in procs]
    for p, (_, err) in zip(procs, outs):
        assert p.returncode == 0, err
    return [out.strip() for out, _ in outs]


def test_init_db_creates_missing_parent_of_db_override(tmp_env, monkeypatch, tmp_path):
    monkeypatch.setenv("CELLQUANT_DB", str(tmp_path / "new folder" / "x.db"))
    run(init_db())
    assert (tmp_path / "new folder" / "x.db").is_file()


def test_empty_secret_file_is_replaced(tmp_env):
    paths.jwt_secret_path().write_text("")
    s = auth.get_secret_key()
    assert len(s) == 64 and paths.jwt_secret_path().read_text().strip() == s


def test_truncated_secret_file_is_replaced(tmp_env):
    paths.jwt_secret_path().write_text("abc123")
    s = auth.get_secret_key()
    assert len(s) == 64 and s != "abc123"


def test_no_temp_files_left_behind(tmp_env):
    auth.get_secret_key()
    assert [p.name for p in tmp_env.glob("jwt.secret*")] == ["jwt.secret"]


def test_many_processes_agree_on_secret(tmp_env):
    code = "from cellquant.auth.auth import get_secret_key; print(get_secret_key())"
    outs = _spawn(code, tmp_env, n=6)
    assert len(set(outs)) == 1 and len(outs[0]) == 64
    assert paths.jwt_secret_path().read_text().strip() == outs[0]


def test_concurrent_admin_seed_leaves_one_admin(tmp_env):
    code = "import asyncio; from cellquant.auth.database import init_db; asyncio.run(init_db())"
    _spawn(code, tmp_env, {"CELLQUANT_ADMIN_USER": "root", "CELLQUANT_ADMIN_PASS": "pw"}, n=4)
    users = run(list_users())
    assert [(u.username, u.role) for u in users] == [("root", "admin")]
