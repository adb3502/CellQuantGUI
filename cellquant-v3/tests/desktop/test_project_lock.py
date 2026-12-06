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


@pytest.fixture
def editor_routes(monkeypatch):
    """The editor routes exist only behind the desktop app's launch gate (404
    otherwise). Turn the gate's flag on after the client's app was built
    without the token middleware, so requests need no token."""
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", "project-lock-test")


def editor_save(masks_dir: Path, base: str, labels) -> dict:
    """The editor's save of ``labels``: a temp file beside the mask, and the
    commit body that asks the engine to put it in place."""
    masks_dir.mkdir(parents=True, exist_ok=True)
    mask = masks_dir / f"{base}_masks.npy"
    tmp = masks_dir / f".{mask.name}.cq-4242-0123456789abcdef.tmp"
    with open(tmp, "wb") as f:
        np.save(f, labels)
    fp = None
    if mask.exists():
        st = mask.stat()
        fp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"condition": COND, "base_name": base, "kind": "cell", "tmp_name": tmp.name,
            "base_fingerprint": fp, "force": False}


def derived_gets(sid: str) -> list:
    """GETs that derive (and cache) files from the project, plus plain reads."""
    base = BASES[0]
    return [
        f"{API}/images/{sid}/{COND}/{base}/C0/render",
        f"{API}/images/{sid}/{COND}/{base}/C0/render?size=0&color=%2300FF00",
        f"{API}/images/{sid}/{COND}/{base}/thumbnail",
        f"{API}/masks/{sid}/{COND}/{base}/render",
        f"{API}/masks/{sid}/{COND}/{base}/render?style=outline",
        f"{API}/masks/{sid}/{COND}/{base}/stats",
        f"{API}/editor/{sid}/prepare?condition={COND}&base_name={base}&kind=cell",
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


def test_read_only_blocks_mutation_allows_reads(client, tmp_project, holder, monkeypatch, editor_routes):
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
    save = editor_save(masks_dir, base, np.zeros((32, 32), np.int32))
    r = client.post(f"{API}/editor/{sid}/commit", json=save)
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
        r = client.post(f"{API}/{router}/run", json={"session_id": sid, "condition": COND})
        assert r.status_code == 423, router
        assert r.json()["detail"] == expected
    assert client.post(f"{API}/training/finetune", json={"session_id": sid}).status_code == 423
    # Session id as a query parameter.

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


def test_writable_session_mutations_pass_through(client, tmp_project, editor_routes):
    sid = scan(client, tmp_project)["session_id"]
    # Reaches the route rather than the guard: the editor's save is put in place.
    m = np.zeros((32, 32), np.int32)
    m[2:8, 2:8] = 1
    masks_dir = output_of(tmp_project) / "masks" / COND
    r = client.post(f"{API}/editor/{sid}/commit", json=editor_save(masks_dir, BASES[0], m))
    assert r.status_code == 200, r.text
    assert r.json()["n_cells"] == 1
    assert np.array_equal(np.load(masks_dir / f"{BASES[0]}_masks.npy"), m)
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
    assert wait_until(lambda: child_can_lock(out), timeout=20)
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
    assert wait_until(lambda: child_can_lock(output_of(a)), timeout=20)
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


def test_read_only_gets_leave_output_untouched(client, tmp_project, holder, tmp_path, editor_routes):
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


def test_read_only_gets_work_on_unwritable_output(client, tmp_project, unwritable, editor_routes):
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


# ── The check follows the session the route acts on ─────────────────────


@pytest.fixture
def two_sessions(client, tmp_project, tmp_path, holder):
    """A read-only session (held by alice) and a writable one, in one engine."""
    out = output_of(tmp_project)
    save_masks(out)
    holder(out, "alice")
    read_only = scan(client, tmp_project)["session_id"]
    assert session_of(read_only).read_only
    mine = tmp_path / "my plate_output"
    save_masks(mine)
    writable = get_session_manager().create_session(output_dir=mine, login=ME)
    assert not writable.read_only
    return read_only, writable.id, mine


def test_whichever_session_the_route_acts_on_is_checked(client, two_sessions):
    """The refusal follows the id the route actually uses, wherever it is."""
    ro, rw, _ = two_sessions
    expected = {"detail": "Project is open read-only — in use by alice"}
    # /run takes its session from the body: a read-only one there is refused,
    # whatever a query string says.
    r = client.post(f"{API}/segmentation/run?session_id={rw}",
                    json={"session_id": ro, "use_gpu": False})
    assert r.status_code == 423 and r.json() == expected
    # /configure acts on the path's session: a read-only one there is refused...
    r = client.post(f"{API}/experiments/{ro}/configure", json={"session_id": rw})
    assert r.status_code == 423 and r.json() == expected
    # ... and a stray body field naming the read-only one changes only the
    # writable session the route acts on.
    r = client.post(f"{API}/experiments/{rw}/configure",
                    json={"session_id": ro, "nuclear_suffix": "C9"})
    assert r.status_code == 200
    assert session_of(rw).channel_config["nuclear_suffix"] == "C9"
    assert session_of(ro).channel_config == {}


@pytest.mark.parametrize("encode", ["empty content type", "utf-8 bom", "utf-16"])
def test_body_encodings_cannot_bypass_read_only(client, tmp_project, holder, encode):
    """Re-review probes: bodies FastAPI parses but a byte sniffer would not."""
    out = output_of(tmp_project)
    holder(out, "alice")
    sid = scan(client, tmp_project)["session_id"]
    before = snapshot(out)
    text = json.dumps({"session_id": sid, "use_gpu": False})
    if encode == "empty content type":
        kwargs = {"content": text.encode(), "headers": {"content-type": ""}}
    elif encode == "utf-8 bom":
        kwargs = {"content": b"\xef\xbb\xbf" + text.encode()}
    else:
        kwargs = {"content": text.encode("utf-16")}
    r = client.post(f"{API}/segmentation/run", **kwargs)
    assert r.status_code == 423, r.text
    assert r.json() == {"detail": "Project is open read-only — in use by alice"}
    assert not get_task_queue().session_busy(sid)
    assert snapshot(out) == before


def test_check_reaches_sync_handlers_and_dependencies():
    """Starlette runs sync handlers and dependencies in a threadpool; the
    request kind must reach them there too."""
    from fastapi import Depends, FastAPI

    from cellquant.api.read_only import enforce_writable, install_read_only_guard

    class Locked:
        read_only = True
        locked_by = "alice"

    def dep():
        enforce_writable(Locked())
        return "ok"

    app = FastAPI()
    install_read_only_guard(app)

    @app.post("/api/v1/x/sync")
    def sync_handler():
        enforce_writable(Locked())
        return {"ok": True}

    @app.post("/api/v1/x/dep")
    def sync_dep(v: str = Depends(dep)):
        return {"ok": v}

    @app.get("/api/v1/x/sync")
    def sync_read():
        enforce_writable(Locked())
        return {"ok": True}

    @app.post("/api/v1/experiments/abc/close")
    def exempt():
        enforce_writable(Locked())
        return {"ok": True}

    c = TestClient(app)
    for url in ("/api/v1/x/sync", "/api/v1/x/dep"):
        r = c.post(url)
        assert r.status_code == 423
        assert r.json() == {"detail": "Project is open read-only — in use by alice"}
    assert c.get("/api/v1/x/sync").status_code == 200
    assert c.post("/api/v1/experiments/abc/close").status_code == 200
    # Outside any request (task workers, preview threads): never refused.
    enforce_writable(Locked())


# ── Every mutating route refuses a read-only session ─────────────────────

# Non-GET routes that never address a session.
NO_SESSION_ROUTES = {
    ("POST", "/api/v1/auth/login"), ("POST", "/api/v1/auth/setup"),
    ("POST", "/api/v1/auth/import-db"), ("POST", "/api/v1/auth/logout"),
    ("POST", "/api/v1/auth/register"),
    ("PATCH", "/api/v1/admin/users/{user_id}"), ("DELETE", "/api/v1/admin/users/{user_id}"),
    ("POST", "/api/v1/projects"), ("PUT", "/api/v1/projects/{project_id}"),
    ("DELETE", "/api/v1/projects/{project_id}"),
    ("POST", "/api/v1/experiments/scan"),
    ("POST", "/api/v1/segmentation/cancel/{task_id}"), ("POST", "/api/v1/nellie/cancel/{task_id}"),
    # AI assistant: consent and admin settings live in the shared database.
    ("POST", "/api/v1/ai/consent"), ("PUT", "/api/v1/ai/admin/settings"),
    ("PUT", "/api/v1/ai/admin/key"), ("DELETE", "/api/v1/ai/admin/key"),
    ("POST", "/api/v1/ai/chat/{conversation_id}/cancel"), ("DELETE", "/api/v1/ai/chat/{conversation_id}"),
    ("POST", "/api/v1/ai/proposals/{proposal_id}/outcome"),
    # Copies the bundled sample into a folder the person chose; no project is open yet.
    ("POST", "/api/v1/samples/copy"),
    # Stops a pyramid build in the per-user cache: writes nothing in any project.
    ("POST", "/api/v1/editor/pyramids/cancel"),
}
# Routes allowed on a read-only session.
EXEMPT_ROUTES = {
    ("POST", "/api/v1/experiments/{session_id}/open-folder"),
    ("POST", "/api/v1/experiments/{session_id}/close"),
    # The assistant only reads the project (tests/ai/test_chat_api.py runs it read-only).
    ("POST", "/api/v1/ai/chat"),
    # Needs a login, which this test's client lacks (401 before the check); its
    # 423 on a read-only project is asserted in tests/ai/test_chat_api.py.
    ("POST", "/api/v1/ai/proposals/{proposal_id}/apply"),
    # Computes statistics from the results in memory and writes nothing; a read-only
    # project gets them too (tests/test_stats_api.py).
    ("POST", "/api/v1/quantification/statistics/{session_id}"),
}
# Requests whose shape cannot be derived from the signature.
RAW_BODIES: dict = {}
PATH_VALUES = {"condition": COND, "base_name": BASES[0], "channel": "C0"}


def _dummy(annotation, scratch: str):
    """A value that passes validation for a field of this type. Strings are
    a scratch path, so a route that wrongly proceeds writes nowhere real."""
    import typing
    from pydantic import BaseModel

    origin = typing.get_origin(annotation)
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if origin is typing.Literal and args:
        return args[0]
    if origin is typing.Union and args:
        return _dummy(args[0], scratch)
    if origin is list or annotation is list:
        return []
    if origin is dict or annotation is dict:
        return {}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _body_for(annotation, None, scratch)
    return {str: scratch, int: 1, float: 1.0, bool: False}.get(annotation, scratch)


def _body_for(model, sid, scratch: str):
    body = {}
    for name, field in model.model_fields.items():
        if name == "session_id":
            body[name] = sid
        elif field.is_required():
            body[name] = _dummy(field.annotation, scratch)
    return body


def _mutating_routes():
    from fastapi.routing import APIRoute

    for route in create_app().routes:
        if not isinstance(route, APIRoute):
            continue
        for method in sorted(route.methods - {"GET", "HEAD", "OPTIONS"}):
            yield method, route


ROUTES = list(_mutating_routes())


@pytest.mark.parametrize("item", ROUTES, ids=[f"{m} {r.path}" for m, r in ROUTES])
def test_every_mutating_route_refuses_read_only_session(
        client, tmp_project, tmp_path, holder, item, monkeypatch):
    """Keeps future routes honest: a mutating route that resolves a read-only
    session and goes on fails here."""
    from pydantic import BaseModel

    method, route = item
    key = (method, route.path)
    if key in NO_SESSION_ROUTES:
        return
    if route.path.startswith(f"{API}/editor/"):
        # The editor routes exist only behind the desktop app's launch gate
        # (404 otherwise). Turn the gate's flag on for them; this client's app
        # was built without the token middleware, so requests need no token.
        monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", "route-coverage-test")
    dependant = route.dependant
    path_names = {p.name for p in dependant.path_params}
    query_names = {p.name for p in dependant.query_params}
    body_params = dependant.body_params

    out = output_of(tmp_project)
    save_masks(out)
    holder(out, "alice")
    sid = scan(client, tmp_project)["session_id"]
    assert session_of(sid).read_only

    url = route.path
    for name in path_names:
        value = sid if name == "session_id" else PATH_VALUES.get(name, "1")
        url = url.replace("{" + name + "}", str(value))
    params = {"session_id": sid} if "session_id" in query_names else None

    kwargs = {}
    addressed = "session_id" in path_names or "session_id" in query_names
    if key in RAW_BODIES:
        kwargs["content"] = RAW_BODIES[key]
    elif body_params:
        model = body_params[0].type_ if len(body_params) == 1 else None
        if isinstance(model, type) and issubclass(model, BaseModel):
            kwargs["json"] = _body_for(model, sid, str(tmp_path / "scratch"))
            addressed = addressed or "session_id" in model.model_fields
        else:
            kwargs["json"] = {}
    assert addressed or key in EXEMPT_ROUTES, (
        f"{method} {route.path} addresses no session in a way this test knows: "
        "add it to NO_SESSION_ROUTES or RAW_BODIES")
    if key in EXEMPT_ROUTES:
        return

    before = snapshot(out)
    r = client.request(method, url, params=params, **kwargs)
    assert r.status_code == 423, f"{method} {url}: {r.status_code} {r.text[:200]}"
    assert r.json() == {"detail": "Project is open read-only — in use by alice"}
    assert not get_task_queue().session_busy(sid)
    assert snapshot(out) == before


def test_large_upload_to_writable_session_passes_untouched(client, two_sessions, editor_routes):
    _, rw, mine = two_sessions
    base = BASES[0]
    assert client.get(f"{API}/masks/{rw}/{COND}/{base}/stats").status_code == 200
    before = (mine / "masks" / COND / f"{base}_masks.npy").read_bytes()
    # A JSON body as large as the old TIFF upload (~23 MB, larger than the
    # guard's JSON cap) reaches the route intact: the route reads the body (a
    # lost body would fail validation with 422) and answers for this session,
    # which has no conditions, with its own 404; never the guard's 413 or 423.
    body = {"condition": COND, "base_name": base, "kind": "cell",
            "tmp_name": ".not-the-editors.tmp", "base_fingerprint": None, "force": False,
            "pad": "x" * (2400 * 2400 * 4)}
    payload = json.dumps(body).encode("utf-8")
    assert len(payload) > 16 * 1024 * 1024
    for headers in ({"content-type": "application/json"}, {}):  # with and without a type
        r = client.post(f"{API}/editor/{rw}/commit", content=payload, headers=headers)
        assert r.status_code not in (413, 423), r.text[:200]
        assert r.status_code == 404 and r.json() == {"detail": f"No condition {COND}"}, r.text[:200]
        assert (mine / "masks" / COND / f"{base}_masks.npy").read_bytes() == before


# ── Closing waits for background previews and refuses new tasks ───────────


def test_folder_released_only_after_previews_stop(client, tmp_path, monkeypatch):
    from cellquant.tiles import thumbnail

    gate = threading.Event()
    rendering = threading.Event()
    real = thumbnail._render_one

    def slow_render(*args):
        rendering.set()
        gate.wait(30)
        real(*args)

    monkeypatch.setattr(thumbnail, "_render_one", slow_render)
    a = make_project(tmp_path / "Saini Lab" / "plate A")
    b = make_project(tmp_path / "Saini Lab" / "plate B")
    try:
        sid_a = scan(client, a)["session_id"]
        assert rendering.wait(10)
        assert get_task_queue().session_active(sid_a)
        monkeypatch.setattr(thumbnail, "_render_one", real)
        scan(client, b)
        # A is closed (404) but a preview is still being written into it.
        assert client.get(f"{API}/experiments/{sid_a}").status_code == 404
        assert not child_can_lock(output_of(a))
    finally:
        gate.set()
    assert wait_until(lambda: child_can_lock(output_of(a)), timeout=20)
    assert wait_until(lambda: not get_task_queue().session_active(sid_a))


def test_closed_or_closing_session_takes_no_tasks(client, tmp_path, busy):
    from cellquant.tasks.queue import SessionClosed

    a = make_project(tmp_path / "Saini Lab" / "plate A")
    b = make_project(tmp_path / "Saini Lab" / "plate B")
    sid_a = scan(client, a)["session_id"]
    gate = busy(sid_a)
    scan(client, b)  # A is now closing, kept open only by its running task
    queue = get_task_queue()
    with pytest.raises(SessionClosed):
        queue.submit(sid_a, "late", lambda task: None)
    # Routes no longer serve it, so they cannot submit to it either.
    r = client.post(f"{API}/segmentation/run", json={"session_id": sid_a, "use_gpu": False})
    assert r.status_code == 404
    gate.set()
    assert wait_until(lambda: session_of(sid_a) is None)
    with pytest.raises(SessionClosed):
        queue.submit(sid_a, "later", lambda task: None)
    assert wait_until(lambda: child_can_lock(output_of(a)), timeout=20)


def test_submit_and_close_cannot_interleave(client, tmp_project):
    """Admission and the busy check share one lock: whichever comes first wins."""
    sid = scan(client, tmp_project)["session_id"]
    manager, queue = get_session_manager(), get_task_queue()
    assert manager._sessions_guard is queue._in_flight_guard
    gate = threading.Event()
    with manager._sessions_guard:
        queue.submit(sid, "first", lambda task: gate.wait(30))
        assert manager.close_session(sid) is False  # sees the task: stays open
    gate.set()
    assert wait_until(lambda: not queue.session_busy(sid))
    assert manager.close_session(sid) is True
    from cellquant.tasks.queue import SessionClosed
    with pytest.raises(SessionClosed):
        queue.submit(sid, "after close", lambda task: None)
