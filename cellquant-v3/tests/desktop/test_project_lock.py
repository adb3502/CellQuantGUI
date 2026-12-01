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
from cellquant.api.dependencies import get_session_manager
from cellquant.auth import current, database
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
    for sid in (first, second):
        assert session_of(sid).read_only is False
        r = client.post(f"{API}/experiments/{sid}/configure", json={})
        assert r.status_code == 200

    manager = get_session_manager()
    # One lock shared by both sessions: dropping one keeps the folder held ...
    manager.delete_session(first)
    assert (out / "session.json").exists(), "a shared folder must not be removed"
    assert not child_can_lock(out)
    # ... dropping the last releases it.
    manager.delete_session(second)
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
    assert r.json()["read_only"] is False
    assert (new / "session.json").exists()
    assert not old.exists()  # emptied and removed, lock files included
    assert child_can_lock(old)
    assert not child_can_lock(new)
    assert session_of(sid).directory == new


def test_set_output_to_held_folder_becomes_read_only(client, tmp_project, tmp_path, holder):
    old = output_of(tmp_project)
    sid = scan(client, tmp_project)["session_id"]
    taken = tmp_path / "taken output"
    holder(taken, "alice")
    r = client.post(f"{API}/experiments/{sid}/set-output", json={"output_path": str(taken)})
    assert r.status_code == 200
    assert r.json()["read_only"] is True and r.json()["locked_by"] == "alice"
    # Nothing was carried into alice's folder; the work stays where it was.
    assert (old / "session.json").exists()
    assert not (taken / "session.json").exists()
    assert child_can_lock(old)
    assert client.post(f"{API}/experiments/{sid}/configure", json={}).status_code == 423


@pytest.fixture
def unwritable(tmp_path):
    """Deny this Windows account write access to a folder, as on a read-only share."""
    if sys.platform != "win32":
        pytest.skip("uses Windows ACLs")
    denied = []

    def deny(folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["icacls", str(folder), "/deny",
                        f"{getpass.getuser()}:(OI)(CI)(W,AD,WD)"],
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
