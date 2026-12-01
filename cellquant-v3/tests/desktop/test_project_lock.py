"""Per-project lock: the second engine to open a project gets it read-only."""
import getpass
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.api.dependencies import get_session_manager, get_task_queue
from cellquant.auth import current, database
from cellquant.sessions.manager import SessionManager
from cellquant.sessions.project_lock import LOCK_NAME, OWNER_NAME, ProjectLock

CHILD = Path(__file__).with_name("project_holder_child.py")
SRC = Path(__file__).resolve().parents[2] / "src"
API = "/api/v1"
ME = "bob"
COND = "Control"
BASES = ["img_XY1001_Z0_T000", "img_XY1002_Z0_T000"]


def wait_until(predicate, timeout=10.0, step=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


def make_project(folder: Path) -> Path:
    """A tiny synthetic experiment: one condition, two single-channel images."""
    cond = folder / COND
    cond.mkdir(parents=True)
    for base in BASES:
        tifffile.imwrite(cond / f"{base}_C0.tif", np.zeros((32, 32), np.uint16))
    return folder


def output_of(folder: Path) -> Path:
    return folder.parent / f"{folder.name}_output"


class Holder:
    """Another engine process holding a project's output folder."""

    def __init__(self, output_dir: Path, login: str, hold: float = 60.0):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, str(CHILD), str(output_dir), login, str(hold)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._ready = threading.Event()
        self.lines = []
        threading.Thread(target=self._watch, daemon=True).start()
        if not self._ready.wait(20):
            self.close()
            raise AssertionError(f"child never took the project lock: {self.lines}")

    def _watch(self):
        for line in self.proc.stdout:
            self.lines.append(line.strip())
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


def child_can_lock(output_dir: Path) -> bool:
    """Whether another process could take the project lock right now."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, str(CHILD), str(output_dir), "probe", "0"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    return r.stdout.strip() == "ready"


@pytest.fixture
def holder():
    started = []

    def start(output_dir, login="alice"):
        h = Holder(output_dir, login)
        started.append(h)
        return h

    yield start
    for h in started:
        h.close()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS",
                "CELLQUANT_LAUNCH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    database._WAL_ENABLED.clear()
    current.set_current_login(ME)
    with TestClient(create_app()) as c:
        yield c
    get_session_manager().release_all_locks()
    current.set_current_login(None)


@pytest.fixture
def tmp_project(tmp_path):
    return make_project(tmp_path / "Saini Lab" / "plate 1")


def scan(c, folder: Path, output: Path | None = None) -> dict:
    body = {"path": str(folder)}
    if output is not None:
        body["output_path"] = str(output)
    r = c.post(f"{API}/experiments/scan", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def session_of(sid: str):
    return get_session_manager().find_session(sid)


@pytest.fixture
def busy():
    """Keep a session busy with a task that runs until released."""
    gates = []

    def hold(sid: str) -> threading.Event:
        gate = threading.Event()
        started = threading.Event()

        def task(_task):
            started.set()
            gate.wait(60)

        get_task_queue().submit(sid, "test-hold", task)
        assert started.wait(10), "task never started"
        gates.append(gate)
        return gate

    yield hold
    for gate in gates:
        gate.set()


def snapshot(folder: Path) -> dict:
    """Every file and folder under ``folder`` with its size and mtime."""
    out = {}
    for p in sorted(folder.rglob("*")):
        st = p.stat()
        out[str(p.relative_to(folder))] = (p.is_dir(), st.st_size, st.st_mtime_ns)
    return out


def save_masks(out: Path) -> None:
    masks_dir = out / "masks" / COND
    masks_dir.mkdir(parents=True, exist_ok=True)
    for base in BASES:
        m = np.zeros((32, 32), np.int32)
        m[2:8, 2:8] = 1
        np.save(masks_dir / f"{base}_masks.npy", m)


def derived_gets(sid: str) -> list:
    """GETs that derive (and cache) files from the project, plus plain reads."""
    base = BASES[0]
    return [
        f"{API}/images/{sid}/{COND}/{base}/C0/render",
        f"{API}/images/{sid}/{COND}/{base}/C0/render?size=0&color=%2300FF00",
        f"{API}/images/{sid}/{COND}/{base}/C0/png",
        f"{API}/images/{sid}/{COND}/{base}/C0/tile/0/0_0.png",
        f"{API}/images/{sid}/{COND}/{base}/thumbnail",
        f"{API}/masks/{sid}/{COND}/{base}/render",
        f"{API}/masks/{sid}/{COND}/{base}/render?style=outline",
        f"{API}/masks/{sid}/{COND}/{base}/tile/0/0_0.png",
        f"{API}/masks/{sid}/{COND}/{base}/stats",
        f"{API}/masks/{sid}/edit-status",
        f"{API}/masks/{sid}/{COND}/{base}/undo-depth",
        f"{API}/training/data/{sid}",
        f"{API}/segmentation/masks/status/{sid}",
    ]


def test_first_opener_gets_lock(client, tmp_project):
    r = scan(client, tmp_project)
    assert r["read_only"] is False and r["locked_by"] is None
    out = output_of(tmp_project)
    assert (out / LOCK_NAME).exists()
    note = json.loads((out / OWNER_NAME).read_text(encoding="utf-8"))
    assert note["login"] == ME
    assert note["pid"] == os.getpid()
    assert note["windows_user"] == getpass.getuser()
    assert ProjectLock(out).owner()["login"] == ME
    assert not child_can_lock(out)


def test_second_process_opens_read_only(client, tmp_project, holder):
    out = output_of(tmp_project)
    holder(out, "alice")
    r = scan(client, tmp_project)
    assert r["read_only"] is True and r["locked_by"] == "alice"
    # It still loads the project ...
    assert [c["name"] for c in r["conditions"]] == [COND]
    assert r["detection"]["n_image_sets"] == 2
    # ... without writing into the holder's folder.
    assert not (out / "session.json").exists()
    assert not (out / "renders").exists()
    assert json.loads((out / OWNER_NAME).read_text(encoding="utf-8"))["login"] == "alice"


def test_read_only_blocks_mutation_allows_reads(client, tmp_project, holder, monkeypatch):
    out = output_of(tmp_project)
    base = BASES[0]
    masks_dir = out / "masks" / COND
    masks_dir.mkdir(parents=True)
    m = np.zeros((32, 32), np.int32)
    m[2:8, 2:8] = 1
    np.save(masks_dir / f"{base}_masks.npy", m)
    before = (masks_dir / f"{base}_masks.npy").read_bytes()

    holder(out, "alice")
    sid = scan(client, tmp_project)["session_id"]
    expected = "Project is open read-only — in use by alice"

    # Session id in the path.
    r = client.put(f"{API}/masks/{sid}/{COND}/{base}/delete-cell", json={"cell_id": 1})
    assert r.status_code == 423
    assert r.json() == {"detail": expected}
    assert (masks_dir / f"{base}_masks.npy").read_bytes() == before
    assert client.post(f"{API}/experiments/{sid}/configure", json={}).status_code == 423
    assert client.post(f"{API}/experiments/{sid}/set-output",
                       json={"output_path": str(out.parent / "elsewhere")}).status_code == 423
    # Session id deeper in the path (export, training).
    assert client.post(f"{API}/export/csv/{sid}").status_code == 423
    assert client.post(f"{API}/export/rois/{sid}/{COND}/{base}").status_code == 423
    assert not (out / "exports").exists()
    assert client.post(f"{API}/training/data/{sid}/collect",
                       json={"condition": COND, "base_name": base}).status_code == 423
    assert client.delete(f"{API}/training/data/{sid}/{COND}/{base}").status_code == 423
    # Session id in the JSON body (task-submitting endpoints), also without
    # a content type, which FastAPI still parses as JSON.
    for router in ("segmentation", "quantification", "nellie", "sabetagal", "tracking", "video"):
        r = client.post(f"{API}/{router}/run", json={"session_id": sid})
        assert r.status_code == 423, router
        assert r.json()["detail"] == expected
    assert client.post(f"{API}/training/finetune", json={"session_id": sid}).status_code == 423
    assert client.post(f"{API}/napari/launch", content=json.dumps(
        {"session_id": sid, "condition": COND, "base_name": base})).status_code == 423
    # Session id as a query parameter.
    assert client.post(f"{API}/segmentation/run?session_id={sid}", json={}).status_code == 423

    # Reads still work.
    r = client.get(f"{API}/experiments/{sid}")
    assert r.status_code == 200
    assert r.json()["read_only"] is True and r.json()["locked_by"] == "alice"
    assert client.get(f"{API}/masks/{sid}/{COND}/{base}/stats").json()["n_cells"] == 1
    assert client.get(f"{API}/segmentation/masks/status/{sid}").status_code == 200

    # Opening the folder in Explorer is allowed.
    opened = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: opened.append(args))
    r = client.post(f"{API}/experiments/{sid}/open-folder", json={})
    assert r.status_code == 200 and opened


def test_writable_session_mutations_pass_through(client, tmp_project):
    sid = scan(client, tmp_project)["session_id"]
    # Reaches the route (no masks yet) rather than the guard.
    r = client.put(f"{API}/masks/{sid}/{COND}/{BASES[0]}/delete-cell", json={"cell_id": 1})
    assert r.status_code == 404
    # A body the guard had to read still reaches the route intact: a lost
    # body would fail validation with 422.
    r = client.post(f"{API}/training/finetune", json={"session_id": sid})
    assert r.status_code == 400 and "training pair" in r.json()["detail"], r.text
    r = client.post(f"{API}/experiments/{sid}/configure", json={"nuclear_suffix": "C0"})
    assert r.status_code == 200
    assert session_of(sid).channel_config["nuclear_suffix"] == "C0"


def test_owner_killed_frees_project(client, tmp_project, holder):
    out = output_of(tmp_project)
    h = holder(out, "alice")
    assert scan(client, tmp_project)["read_only"] is True
    h.kill()
    # The killed holder's note is left behind; it must not keep the folder.
    assert wait_until(lambda: scan(client, tmp_project)["read_only"] is False)
    r = scan(client, tmp_project)
    assert r["read_only"] is False and r["locked_by"] is None
    assert json.loads((out / OWNER_NAME).read_text(encoding="utf-8"))["login"] == ME


def test_stale_owner_note_is_ignored(client, tmp_project):
    out = output_of(tmp_project)
    out.mkdir()
    (out / OWNER_NAME).write_text(json.dumps({"login": "ghost", "pid": 1}), encoding="utf-8")
    assert ProjectLock(out).owner() is None
    r = scan(client, tmp_project)
    assert r["read_only"] is False and r["locked_by"] is None


def test_rescan_same_folder_same_engine_stays_writable(client, tmp_project):
    out = output_of(tmp_project)
    first = scan(client, tmp_project)["session_id"]
    second = scan(client, tmp_project)["session_id"]
    assert first != second
    # The re-scan replaced the first session without ever letting go of the
    # folder: it is still this engine's, and writable.
    assert client.get(f"{API}/experiments/{first}").status_code == 404
    assert session_of(second).read_only is False
    assert client.post(f"{API}/experiments/{second}/configure", json={}).status_code == 200
    assert not child_can_lock(out)

    assert client.post(f"{API}/experiments/{second}/close").status_code == 200
    assert child_can_lock(out)
    assert (out / "session.json").exists()


def test_sessions_of_one_folder_share_one_lock(client, tmp_project):
    out = output_of(tmp_project)
    manager = get_session_manager()
    a = manager.create_session(output_dir=out, login=ME)
    b = manager.create_session(output_dir=out, login=ME)
    assert not a.read_only and not b.read_only
    manager.close_session(a.id)
    assert not child_can_lock(out)
    manager.close_session(b.id)
    assert child_can_lock(out)


def test_release_all_locks_frees_projects(client, tmp_project):
    out = output_of(tmp_project)
    scan(client, tmp_project)
    assert not child_can_lock(out)
    get_session_manager().release_all_locks()
    assert child_can_lock(out)


def test_rescan_restores_saved_masks(client, tmp_project):
    """Existing behaviour: scanning a folder whose output already holds work
    (from an earlier run or another window) finds its masks and results.

    Nothing is loaded eagerly; the routes read masks and results from the
    output folder on demand, so a second window sees the same state.
    """
    out = output_of(tmp_project)
    (out / "session.json").parent.mkdir(parents=True)
    (out / "session.json").write_text(json.dumps({"id": "earlier", "conditions": {}}),
                                      encoding="utf-8")
    masks_dir = out / "masks" / COND
    masks_dir.mkdir(parents=True)
    for i, base in enumerate(BASES):
        m = np.zeros((32, 32), np.int32)
        for cell in range(i + 2):
            m[cell * 4:cell * 4 + 3, 0:3] = cell + 1
        np.save(masks_dir / f"{base}_masks.npy", m)
    (out / "results").mkdir()
    pd.DataFrame({"Condition": [COND] * 3, "ImageSet": BASES[:1] * 3, "CellID": [1, 2, 3]}
                 ).to_parquet(out / "results" / "ctcf_results.parquet", index=False)

    sid = scan(client, tmp_project)["session_id"]
    status = client.get(f"{API}/segmentation/masks/status/{sid}").json()
    assert status["total_masks"] == 2 and status["is_complete"] is True
    assert status["conditions"][0]["base_names"] == sorted(BASES)
    assert status["has_results"] is True and status["results_n_cells"] == 3
    for i, base in enumerate(BASES):
        stats = client.get(f"{API}/masks/{sid}/{COND}/{base}/stats").json()
        assert stats["n_cells"] == i + 2
    assert client.get(f"{API}/quantification/results/{sid}/page/1").status_code == 200
    assert len(session_of(sid).results_df) == 3


def test_folder_with_spaces_and_unicode(client, tmp_path):
    folder = make_project(tmp_path / "Saini Lab" / "β-gal plate 1")
    r = scan(client, folder)
    assert r["read_only"] is False
    assert Path(r["output_path"]) == output_of(folder)
    assert (output_of(folder) / LOCK_NAME).exists()


def renders_done(output_dir: Path) -> bool:
    """The scan's background preview rendering has written every image."""
    return all((output_dir / "renders" / COND / b / "C0_800_gray.jpg").exists() for b in BASES)


def test_set_output_moves_the_lock(client, tmp_project, tmp_path):
    old = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    assert wait_until(lambda: renders_done(old))  # nothing still writing into old
    new = tmp_path / "other place" / "moved output"
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(new)})
    assert r.status_code == 200
    assert (new / "session.json").exists()
    assert not old.exists()  # emptied and removed, lock files included
    assert child_can_lock(old)
    assert not child_can_lock(new)
    assert session_of(sid).directory == new


def assert_unchanged_and_still_held(c, sid: str, old: Path) -> None:
    session = session_of(sid)
    assert session.directory == old
    assert session.read_only is False and session.locked_by is None
    assert (old / "session.json").exists()
    assert not child_can_lock(old), "the original lock must still be held"
    assert c.post(f"{API}/experiments/{sid}/configure", json={}).status_code == 200


def test_set_output_to_held_folder_is_refused(client, tmp_project, tmp_path, holder):
    old = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    taken = tmp_path / "taken output"
    holder(taken, "alice")
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(taken)})
    assert r.status_code == 423
    assert r.json() == {"detail": "That output folder is in use by alice"}
    assert not (taken / "session.json").exists()
    assert_unchanged_and_still_held(client, sid, old)


def test_set_output_to_unwritable_folder_is_refused(client, tmp_project, tmp_path, unwritable):
    old = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    target = unwritable(tmp_path / "locked share")
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(target)})
    assert r.status_code == 423
    assert r.json() == {"detail": "That output folder is not writable"}
    assert_unchanged_and_still_held(client, sid, old)


def test_set_output_while_tasks_run_is_refused(client, tmp_project, tmp_path, busy):
    old = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    gate = busy(sid)
    new = tmp_path / "new output"
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(new)})
    assert r.status_code == 409
    assert r.json() == {
        "detail": "Wait for running tasks to finish before changing the output folder"}
    assert not new.exists()
    assert_unchanged_and_still_held(client, sid, old)
    gate.set()
    assert wait_until(lambda: not get_task_queue().session_busy(sid))
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(new)})
    assert r.status_code == 200


def test_scanning_another_project_frees_the_first(client, tmp_path):
    a = make_project(tmp_path / "Saini Lab" / "plate A")
    b = make_project(tmp_path / "Saini Lab" / "plate B")
    sid_a = scan(client, a)["session_id"]
    assert not child_can_lock(output_of(a))
    sid_b = scan(client, b)["session_id"]
    assert child_can_lock(output_of(a))
    assert not child_can_lock(output_of(b))
    assert client.get(f"{API}/experiments/{sid_a}").status_code == 404
    assert client.get(f"{API}/experiments/{sid_b}").status_code == 200
    # Closing deletes nothing.
    assert (output_of(a) / "session.json").exists()


def test_busy_session_is_released_when_its_task_ends(client, tmp_path, busy):
    a = make_project(tmp_path / "Saini Lab" / "plate A")
    b = make_project(tmp_path / "Saini Lab" / "plate B")
    sid_a = scan(client, a)["session_id"]
    gate = busy(sid_a)
    scan(client, b)
    # Still running: A stays open and locked.
    assert session_of(sid_a) is not None
    assert not child_can_lock(output_of(a))
    gate.set()
    assert wait_until(lambda: session_of(sid_a) is None)
    assert child_can_lock(output_of(a))
    assert (output_of(a) / "session.json").exists()


def test_close_endpoint(client, tmp_project, busy):
    out = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    assert wait_until(lambda: renders_done(out))  # nothing still writing into out
    gate = busy(sid)
    r = client.post(f"{API}/experiments/{sid}/close")
    assert r.status_code == 409
    assert r.json() == {"detail": "Wait for running tasks to finish before closing this project"}
    assert not child_can_lock(out)
    gate.set()
    assert wait_until(lambda: not get_task_queue().session_busy(sid))
    before = snapshot(out)
    assert client.post(f"{API}/experiments/{sid}/close").status_code == 200
    assert child_can_lock(out)
    assert client.get(f"{API}/experiments/{sid}").status_code == 404
    assert client.post(f"{API}/experiments/{sid}/close").status_code == 404
    # Nothing of the analysis was removed (only the lock's own files went).
    after = snapshot(out)
    assert {k: v for k, v in before.items() if k not in (LOCK_NAME, OWNER_NAME)} == after


def test_close_allowed_for_read_only_session(client, tmp_project, holder):
    out = output_of(tmp_project)
    holder(out, "alice")
    sid = scan(client, tmp_project)["session_id"]
    assert session_of(sid).read_only
    assert client.post(f"{API}/experiments/{sid}/close").status_code == 200
    assert client.get(f"{API}/experiments/{sid}").status_code == 404
    assert ProjectLock(out).owner()["login"] == "alice"


def test_delete_and_cleanup_never_remove_a_project_output(tmp_path):
    manager = SessionManager(base_dir=tmp_path / "scratch sessions")
    out = tmp_path / "Saini Lab" / "plate 1_output"
    save_masks(out)
    mask_file = out / "masks" / COND / f"{BASES[0]}_masks.npy"
    project = manager.create_session(output_dir=out, login=ME)
    manager.delete_session(project.id)
    assert mask_file.exists()

    manager.create_session(output_dir=out, login=ME)
    scratch = manager.create_session()
    assert scratch.directory.exists()
    manager._last_access = {sid: 0.0 for sid in manager._last_access}  # all stale
    assert manager.cleanup_sync(max_age_hours=1) >= 2
    assert mask_file.exists()
    assert not scratch.directory.exists()  # its own scratch folder does go
    assert manager.active_sessions == 0
    assert child_can_lock(out)


def test_read_only_gets_leave_output_untouched(client, tmp_project, holder, tmp_path):
    out = output_of(tmp_project)
    save_masks(out)
    holder(out, "alice")
    sid = scan(client, tmp_project)["session_id"]
    assert session_of(sid).read_only
    before = snapshot(out)
    for url in derived_gets(sid):
        r = client.get(url)
        assert r.status_code == 200, (url, r.text)
    assert snapshot(out) == before
    cache = tmp_path / "local cache"
    assert any(p.suffix in (".jpg", ".png") for p in cache.rglob("*")), "previews cached locally"


def test_read_only_gets_work_on_unwritable_output(client, tmp_project, unwritable):
    out = output_of(tmp_project)
    save_masks(out)
    unwritable(out)
    sid = scan(client, tmp_project)["session_id"]
    assert session_of(sid).read_only and session_of(sid).locked_by is None
    before = snapshot(out)
    for url in derived_gets(sid):
        r = client.get(url)
        assert r.status_code == 200, (url, r.text)
    assert snapshot(out) == before


def test_writable_session_still_caches_in_output(client, tmp_project):
    out = output_of(tmp_project)
    save_masks(out)
    sid = scan(client, tmp_project)["session_id"]
    assert client.get(f"{API}/masks/{sid}/{COND}/{BASES[0]}/render").status_code == 200
    assert list((out / "renders" / COND / BASES[0]).glob("mask_*"))


@pytest.fixture
def unwritable(tmp_path):
    """Deny this Windows account write access to a folder, as on a read-only share."""
    if sys.platform != "win32":
        pytest.skip("uses Windows ACLs")
    denied = []

    def deny(folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["icacls", str(folder), "/deny",
                        # Specific write rights only: the generic W also
                        # denies SYNCHRONIZE, which blocks reads too.
                        f"{getpass.getuser()}:(OI)(CI)(WD,AD,WEA,WA)"],
                       check=True, capture_output=True)
        denied.append(folder)
        return folder

    yield deny
    for folder in denied:
        subprocess.run(["icacls", str(folder), "/remove:d", getpass.getuser()],
                       check=True, capture_output=True)


def test_unwritable_output_folder_opens_read_only(client, tmp_project, unwritable):
    out = unwritable(output_of(tmp_project))
    r = scan(client, tmp_project)
    assert r["read_only"] is True and r["locked_by"] is None
    assert [c["name"] for c in r["conditions"]] == [COND]
    sid = r["session_id"]
    r = client.post(f"{API}/experiments/{sid}/configure", json={})
    assert r.status_code == 423
    assert r.json() == {
        "detail": "Project is open read-only — the output folder is not writable"}
    assert client.get(f"{API}/experiments/{sid}").status_code == 200
    assert not (out / LOCK_NAME).exists()


def test_uncreatable_output_folder_opens_read_only(client, tmp_project, tmp_path):
    blocker = tmp_path / "a file"
    blocker.write_text("not a folder", encoding="utf-8")
    r = scan(client, tmp_project, output=blocker / "output")
    assert r["read_only"] is True and r["locked_by"] is None
