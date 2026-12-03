"""GET /api/v1/system/status: this engine's jobs, the GPU name and who holds the GPU."""
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cellquant import system_info
from cellquant.api.app import create_app
from cellquant.api.dependencies import get_task_queue

TOKEN = "t0ken-with-enough-entropy-1234567890"
HEADER = "X-CellQuant-Launch"
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    # No nvidia-smi on PATH (and nothing cached from an earlier call).
    empty = tmp_path / "no gpu tools"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    system_info.reset_cache_for_test()
    with TestClient(create_app(), headers={HEADER: TOKEN}) as c:
        yield c


def test_status_lists_this_engines_tasks(client, monkeypatch):
    queue = get_task_queue()
    monkeypatch.setattr(queue, "admit", None)  # no real session: admit the stub task
    started = threading.Event()
    release = threading.Event()

    def job(task):
        started.set()
        release.wait(10)
        return {}

    task_id = queue.submit("session-a", "segmentation", job)
    try:
        assert started.wait(10)
        body = client.get("/api/v1/system/status").json()
        items = [t for t in body["tasks"] if t["task_id"] == task_id]
        assert len(items) == 1
        item = items[0]
        assert item["kind"] == "segmentation"
        assert item["session_id"] == "session-a"
        assert item["state"] in {"queued", "running"}
        assert item["started_at"] is not None
    finally:
        release.set()
    end = time.monotonic() + 10
    while time.monotonic() < end:
        items = [t for t in client.get("/api/v1/system/status").json()["tasks"] if t["task_id"] == task_id]
        if items and items[0]["state"] == "done":
            break
        time.sleep(0.05)
    assert items[0]["state"] == "done"
    assert items[0]["progress"] == 100.0


def test_list_tasks_is_a_snapshot_filtered_by_session():
    from cellquant.tasks.queue import TaskQueue

    queue = TaskQueue(max_workers=1)
    a = queue.submit("a", "quantification", lambda task: {})
    b = queue.submit("b", "tracking", lambda task: {})
    snapshot = queue.list_tasks({"a"})
    assert [t.id for t in snapshot] == [a]
    assert {t.id for t in queue.list_tasks()} >= {a, b}
    snapshot.clear()
    assert queue.get_task(a) is not None


def test_status_without_nvidia_smi_reports_no_gpu(client):
    body = client.get("/api/v1/system/status").json()
    assert body["gpu"] == {"name": None, "available": False}
    assert "gpu_holder" in body


def test_status_requires_the_launch_token(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", TOKEN)
    with TestClient(create_app()) as c:
        r = c.get("/api/v1/system/status")
    assert r.status_code == 401
    assert r.json() == {"detail": "launch token required"}


def test_waiting_for_gpu_is_its_own_state():
    from cellquant.api.routers.system import task_state
    from cellquant.tasks.queue import TaskInfo

    assert task_state(TaskInfo(id="1", session_id="s", task_type="segmentation")) == "queued"
    waiting = TaskInfo(id="1", session_id="s", task_type="segmentation", status="running", stage="waiting_gpu")
    assert task_state(waiting) == "waiting_gpu"
    by_message = TaskInfo(id="1", session_id="s", task_type="x", status="running", message="Waiting for GPU — in use by bo")
    assert task_state(by_message) == "waiting_gpu"
    for status, state in [("running", "running"), ("complete", "done"), ("error", "failed"), ("cancelled", "cancelled")]:
        assert task_state(TaskInfo(id="1", session_id="s", task_type="x", status=status)) == state


def _run_isolated(code: str, env_extra: dict, tmp_path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC), **env_extra)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                          env=env, cwd=tmp_path, timeout=120)


def test_gpu_name_is_cached_and_never_imports_torch(tmp_path):
    fake_dir = tmp_path / "fake bin"
    fake_dir.mkdir()
    counter = tmp_path / "calls.txt"
    (fake_dir / "nvidia-smi.cmd").write_text(f'@echo off\r\necho x>>"{counter}"\r\necho NVIDIA RTX A4000\r\n')
    result = _run_isolated(
        """
        import sys
        import cellquant.api.app  # the engine as it starts
        from cellquant.system_info import gpu_name
        print(gpu_name()); print(gpu_name())
        print("torch" in sys.modules)
        """,
        {"PATH": str(fake_dir) + os.pathsep + os.environ.get("PATH", "")},
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[-3:] == ["NVIDIA RTX A4000", "NVIDIA RTX A4000", "False"]
    assert counter.read_text().count("x") == 1


def test_gpu_name_times_out_quietly(tmp_path):
    fake_dir = tmp_path / "slow bin"
    fake_dir.mkdir()
    (fake_dir / "nvidia-smi.cmd").write_text("@echo off\r\nping -n 6 127.0.0.1 >nul\r\necho late\r\n")
    result = _run_isolated(
        """
        import time
        from cellquant.system_info import gpu_name
        t = time.monotonic(); name = gpu_name(); print(name, round(time.monotonic() - t, 1))
        """,
        {"PATH": str(fake_dir) + os.pathsep + os.environ.get("PATH", "")},
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    name, seconds = result.stdout.split()
    assert name == "None"
    assert float(seconds) < 2.5
