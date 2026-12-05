"""Machine-wide GPU queue: one GPU job at a time across engine processes."""
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import pytest

from cellquant import paths
from cellquant.core import gpu_lock
from cellquant.core.gpu_lock import GpuWaitCancelled, gpu_slot, read_holder
from cellquant.tasks.queue import TaskQueue

CHILD = Path(__file__).with_name("gpu_holder_child.py")
SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    data = tmp_path / "shared data dir"  # a space, as on real Windows paths
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(data))
    return data


def wait_until(predicate, timeout=10.0, step=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


class Child:
    """Another engine process holding the GPU slot."""

    def __init__(self, login: str, hold: float):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, str(CHILD), login, str(hold)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._ready = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()
        if not self._ready.wait(20):
            self.proc.kill()
            raise AssertionError("child never took the GPU slot: " + self.proc.stderr.read())

    def _watch(self):
        for line in self.proc.stdout:
            if line.strip() == "ready":
                self._ready.set()

    def kill(self):
        self.proc.kill()
        self.proc.wait(10)

    def close(self):
        if self.proc.poll() is None:
            self.kill()
        else:
            self.proc.wait(10)
        self.proc.stdout.close()
        self.proc.stderr.close()


@pytest.fixture
def child(data_dir):
    started = []

    def start(login="child-user", hold=60.0):
        c = Child(login, hold)
        started.append(c)
        return c

    yield start
    for c in started:
        c.close()


# ── gpu_slot / read_holder ──────────────────────────────────────


def test_slot_writes_and_clears_holder(data_dir):
    with gpu_slot("alice", "segmentation"):
        h = read_holder()
        assert h["login"] == "alice"
        assert h["pid"] == os.getpid()
        assert h["task_type"] == "segmentation"
        assert h["windows_user"]
        assert h["since"]
    assert read_holder() is None
    assert not paths.gpu_holder_path().exists()


def test_second_process_waits_then_runs(child):
    child(hold=1.5)
    waits = []
    t0 = time.monotonic()
    with gpu_slot("parent", "segmentation", on_wait=waits.append, poll=0.05):
        elapsed = time.monotonic() - t0
        assert read_holder()["login"] == "parent"
    assert waits and waits[0]["login"] == "child-user"
    assert elapsed >= 1.0


def test_cancel_while_waiting_raises(child):
    child()
    t0 = time.monotonic()
    with pytest.raises(GpuWaitCancelled):
        with gpu_slot("bob", "x", is_cancelled=lambda: time.monotonic() - t0 > 0.3, poll=0.05):
            pytest.fail("ran while another process held the GPU")
    # Cancelling left nothing held in this process.
    assert read_holder()["login"] == "child-user"


def test_holder_killed_releases_lock(child):
    c = child()
    assert read_holder()["login"] == "child-user"
    c.kill()
    t0 = time.monotonic()
    with gpu_slot("bob", "x", poll=0.05):
        assert read_holder()["login"] == "bob"  # the dead holder's note was overwritten
    assert time.monotonic() - t0 < 3
    assert read_holder() is None


def test_stale_holder_note_ignored(data_dir):
    note = {"login": "ghost", "windows_user": "ghost", "pid": 999999,
            "task_type": "segmentation", "since": "2026-01-01T00:00:00+00:00"}
    paths.gpu_holder_path().write_text(json.dumps(note))
    assert read_holder() is None
    with gpu_slot("alice", "segmentation"):
        assert read_holder()["login"] == "alice"


def test_unparsable_holder_note_ignored(data_dir):
    with gpu_slot("alice", "segmentation"):
        paths.gpu_holder_path().write_text("{not json")
        assert read_holder() is None


def test_threads_in_one_process_serialize(data_dir):
    inside, overlaps = [], []

    def job(name):
        with gpu_slot(name, "x", poll=0.02):
            inside.append(name)
            if len(inside) > 1:
                overlaps.append(list(inside))
            time.sleep(0.2)
            inside.remove(name)

    threads = [threading.Thread(target=job, args=(f"t{i}",)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not overlaps
    assert read_holder() is None


# ── TaskQueue integration ───────────────────────────────────────


def test_queue_gpu_task_reports_waiting_stage(child):
    c = child()
    q = TaskQueue()
    msgs = []
    q.register_ws_callback("s1", msgs.append)
    ran = threading.Event()

    task_id = q.submit("s1", "segmentation", lambda task: ran.set() or {"ok": 1}, gpu=True)
    task = q.get_task(task_id)
    assert wait_until(lambda: task.stage == "waiting_gpu")
    assert task.status == "running"
    assert "in use by child-user" in task.message
    assert task.started_at is None and task.elapsed == 0.0
    assert any(m["stage"] == "waiting_gpu" and "child-user" in m["message"] for m in msgs)
    assert not ran.is_set()

    c.kill()
    assert wait_until(lambda: task.status == "complete")
    assert ran.is_set()
    assert task.result == {"ok": 1}
    assert task.stage != "waiting_gpu" and "Waiting for GPU" not in task.message
    assert task.started_at is not None
    assert read_holder() is None


def test_queue_cancel_while_waiting_for_gpu(child):
    child()
    q = TaskQueue()
    ran = threading.Event()
    task_id = q.submit("s1", "segmentation", lambda task: ran.set(), gpu=True)
    task = q.get_task(task_id)
    assert wait_until(lambda: task.stage == "waiting_gpu")

    assert q.cancel_task(task_id) is True
    # The waiting worker notices at its next poll and ends the task.
    assert wait_until(lambda: task.message == "Cancelled while waiting for the GPU")
    assert task.status == "cancelled" and task.stage == ""
    assert not ran.is_set()


def test_queue_cancel_pending_task_never_runs(data_dir):
    q = TaskQueue(max_workers=1)
    gate = threading.Event()
    ran = threading.Event()
    blocker = q.submit("s1", "export", lambda task: gate.wait(10))
    queued = q.submit("s1", "export", lambda task: ran.set())
    assert q.get_task(queued).status == "pending"
    assert q.cancel_task(queued) is True
    gate.set()
    assert wait_until(lambda: q.get_task(blocker).status == "complete")
    time.sleep(0.1)
    assert q.get_task(queued).status == "cancelled"
    assert not ran.is_set()


def test_queue_non_gpu_task_does_not_take_lock(child):
    child()
    q = TaskQueue()
    seen = []
    task_id = q.submit("s1", "export", lambda task: seen.append(read_holder()) or "done")
    task = q.get_task(task_id)
    assert wait_until(lambda: task.status == "complete", timeout=3)
    assert task.result == "done"
    assert seen[0]["login"] == "child-user"  # the other engine still holds the GPU


def test_queue_gpu_tasks_in_one_engine_serialize(data_dir):
    q = TaskQueue(max_workers=2)
    inside, overlaps = [], []

    def job(task):
        inside.append(task.id)
        if len(inside) > 1:
            overlaps.append(list(inside))
        time.sleep(0.3)
        inside.remove(task.id)

    ids = [q.submit("s1", "segmentation", job, gpu=True) for _ in range(2)]
    assert wait_until(lambda: all(q.get_task(i).status == "complete" for i in ids))
    assert not overlaps


def test_queue_gpu_task_error_frees_locals_before_lock_release(data_dir, monkeypatch):
    """A failing GPU task must not keep its model alive while the next job starts."""

    class Model:
        pass

    refs, alive_at_release, holder_at_release = [], [], []

    def fake_release():
        import gc
        gc.collect()
        alive_at_release.append(refs[0]() is not None)
        holder_at_release.append(read_holder())

    monkeypatch.setattr(gpu_lock, "release_gpu_memory", fake_release)

    def failing(task):
        model = Model()
        refs.append(weakref.ref(model))
        raise RuntimeError("CUDA out of memory")

    q = TaskQueue()
    task = q.get_task(q.submit("s1", "segmentation", failing, gpu=True))
    assert wait_until(lambda: task.status == "error")
    assert alive_at_release == [False]
    assert holder_at_release[0] is not None  # still inside the slot
    assert "CUDA out of memory" in task.message and task.error_code == "gpu"
    assert "failing" in task.trace and "RuntimeError" in task.trace
    assert read_holder() is None


def test_failing_lock_release_still_frees_the_thread_guard(data_dir, monkeypatch):
    # data_dir points CELLQUANT_DATA_DIR at a temp dir for the whole test; only
    # the patched lock factory is restored (monkeypatch.context), never the env.
    real_new_lock = gpu_lock._new_lock

    class Boom:
        def __init__(self, inner):
            self._inner = inner

        def acquire(self, *a, **k):
            return self._inner.acquire(*a, **k)

        def release(self):
            self._inner.release()
            raise OSError("release failed")

    with monkeypatch.context() as m:
        m.setattr(gpu_lock, "_new_lock", lambda: Boom(real_new_lock()))
        with pytest.raises(OSError):
            with gpu_slot("alice", "segmentation"):
                pass
    assert str(paths.gpu_lock_path()).startswith(str(data_dir))
    # The next GPU task in this engine must not wait forever: if the thread
    # guard leaked, this would poll until cancelled.
    waited = time.monotonic()
    with gpu_slot("bob", "segmentation", poll=0.05, is_cancelled=lambda: time.monotonic() - waited > 3):
        assert read_holder()["login"] == "bob"


def test_release_does_not_create_a_cuda_context(monkeypatch):
    import types

    calls = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        synchronize=lambda: calls.append("sync"),
        empty_cache=lambda: calls.append("empty"),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    gpu_lock.release_gpu_memory()
    assert calls == []
    cuda.is_initialized = lambda: True
    gpu_lock.release_gpu_memory()
    assert calls == ["sync", "empty"]
