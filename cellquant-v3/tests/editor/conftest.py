"""Shared fixtures for the ROI editor engine tests.

* ``tiny_project`` yields ``(client, session_id, output_dir)``: a scanned,
  writable project (2 conditions c1/c2 x 2 image sets A1/A2 x 2 channels
  DAPI/GFP, 300x200 u16; A1 has a saved cell mask; c1 has a nuclear suffix).
* ``tiny_project_read_only`` yields the same triple for the same files, but
  another process holds the project lock as login ``alice`` before the scan,
  so the session is read-only with ``locked_by == "alice"``.
* ``tiny_project_quantified`` is ``tiny_project`` after a real quantification
  run (CPU, no mito markers): see the fixture for which cells it flags.
* ``tiny_project_signed_in`` is ``tiny_project`` after first-run setup made
  ``bob`` a real user and signed him in, so ``get_current_login()`` names him.
* ``holder`` is a factory, ``holder(output_dir, login)``. It must be called
  BEFORE a scan: a scan in this process takes the lock first.
* ``tiny_video_project`` is ``tiny_project`` plus image set ``V1`` in c1: a
  3-frame u16 time-lapse per channel, with its saved projection
  (``projections/c1/V1_projection.npy``) and video mask
  (``masks/c1/V1_video_masks.npy`` = ``make_mask()``), as the video task leaves them.
* ``tiny_project_tracked`` is ``tiny_project`` with tracked masks for c1/A1
  and c1/A2 injected into ``session.tracked_masks`` (as the tracking task does).

The editor routes exist only behind the desktop app's per-launch token, so
every engine here is started with one and every request sends it.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.api.dependencies import get_session_manager
from cellquant.auth import current, database
from cellquant.editor import pyramid

API = "/api/v1"
ME = "bob"
LAUNCH_TOKEN = "editor-test-launch-token-0123456789"
LAUNCH_HEADER = "X-CellQuant-Launch"
CHILD = Path(__file__).resolve().parents[1] / "desktop" / "project_holder_child.py"
SRC = Path(__file__).resolve().parents[2] / "src"
CONDITIONS = ("c1", "c2")
BASES = ("A1", "A2")
CHANNELS = ("DAPI", "GFP")
SHAPE = (200, 300)  # height, width


def make_mask(shape=SHAPE) -> np.ndarray:
    """Deterministic cell mask: three rectangles labelled 1..3."""
    m = np.zeros(shape, np.int32)
    m[10:40, 10:50] = 1
    m[60:100, 120:170] = 2
    m[150:190, 200:280] = 3
    return m


def make_images(folder: Path) -> None:
    """Two conditions x two image sets x two u16 channels, A1 with a saved mask."""
    rng = np.random.default_rng(7)
    for cond in CONDITIONS:
        (folder / cond).mkdir(parents=True)
        for base in BASES:
            for ch in CHANNELS:
                img = rng.integers(0, 4000, SHAPE).astype(np.uint16)
                tifffile.imwrite(folder / cond / f"{base}_{ch}.tif", img)
    out = output_of(folder)
    for cond in CONDITIONS:
        masks = out / "masks" / cond
        masks.mkdir(parents=True)
        np.save(masks / "A1_masks.npy", make_mask())


def output_of(folder: Path) -> Path:
    return folder.parent / f"{folder.name}_output"


def snapshot(folder: Path) -> dict:
    """Every file and folder under ``folder`` with its size and mtime."""
    out = {}
    for p in sorted(folder.rglob("*")):
        st = p.stat()
        out[str(p.relative_to(folder))] = (p.is_dir(), st.st_size, st.st_mtime_ns)
    return out


def open_project(client, folder: Path) -> str:
    """Scan ``folder`` and fix the nuclear channel: c1 has one, c2 does not."""
    r = client.post(f"{API}/experiments/scan", json={"path": str(folder)})
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    session = get_session_manager().find_session(sid)
    session.conditions["c1"]["nuclear_suffix"] = "DAPI"
    session.conditions["c2"]["nuclear_suffix"] = None
    return sid


def get_prepare(client, sid, cond, base, kind="cell") -> dict:
    r = client.get(f"{API}/editor/{sid}/prepare",
                   params={"condition": cond, "base_name": base, "kind": kind})
    assert r.status_code == 200, r.text
    return r.json()


def prepare_raw(client, sid, cond, base, kind="cell"):
    return client.get(f"{API}/editor/{sid}/prepare",
                      params={"condition": cond, "base_name": base, "kind": kind})


@pytest.fixture
def engine_client(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    for var in ("CELLQUANT_DB", "JWT_SECRET", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        monkeypatch.delenv(var, raising=False)
    # Started by the desktop app: the launch-token gate is on, and the token is sent.
    monkeypatch.setenv("CELLQUANT_LAUNCH_TOKEN", LAUNCH_TOKEN)
    database._WAL_ENABLED.clear()
    current.set_current_login(ME)
    with TestClient(create_app(), headers={LAUNCH_HEADER: LAUNCH_TOKEN}) as c:
        yield c
        pyramid.wait_idle()
    get_session_manager().release_all_locks()
    current.set_current_login(None)


@pytest.fixture
def tiny_files(tmp_path):
    folder = tmp_path / "Saini Lab" / "plate 1"
    make_images(folder)
    return folder


@pytest.fixture
def tiny_project(engine_client, tiny_files):
    """(client, session_id, output_dir) of a scanned, writable tiny project."""
    sid = open_project(engine_client, tiny_files)
    yield engine_client, sid, output_of(tiny_files)


def make_spread_mask(shape=SHAPE) -> np.ndarray:
    """Five cells of about 2000 px (1900..2100): beside ``make_mask``'s cells
    they make cell 1 (1200 px) a clear area outlier of its condition."""
    m = np.zeros(shape, np.int32)
    for i, (h, w) in enumerate([(38, 50), (40, 50), (42, 50), (40, 50), (41, 50)]):
        y, x = 10 + (i // 3) * 80, 10 + (i % 3) * 90
        m[y:y + h, x:x + w] = i + 1
    return m


class _QuietQueue:
    """The task queue as a quantification run sees it, with nobody listening."""

    def update_progress(self, task, **kwargs):
        for k, v in kwargs.items():
            setattr(task, k, v)


@pytest.fixture
def tiny_project_quantified(tiny_project):
    """``tiny_project`` quantified for real, on the CPU, with no mito markers.

    Before the run c1/A2 gets a mask (``make_spread_mask``), so c1 has enough
    cells for outlier detection. The run measures GFP with ``max_area=3000``:
    in c1/A1 cell 3 (3200 px) is QC-rejected (no result row), cell 1 is an
    area outlier and cell 2 is clean. Yields ``(client, session_id, output_dir)``.
    """
    from cellquant.tasks.queue import TaskInfo
    from cellquant.tasks.worker import run_quantification_task

    client, sid, out = tiny_project
    session = get_session_manager().find_session(sid)
    spread = make_spread_mask()
    np.save(out / "masks" / "c1" / "A2_masks.npy", spread)
    for cond in CONDITIONS:
        session.masks.setdefault(cond, {})["A1"] = np.load(out / "masks" / cond / "A1_masks.npy")
    session.masks["c1"]["A2"] = spread
    task = TaskInfo(id="quant", session_id=sid, task_type="quantification", status="running")
    result = run_quantification_task(task, _QuietQueue(), session, {
        "marker_suffixes": ["GFP"],
        "marker_names": ["GFP"],
        "background_method": "auto",
        "qc_filters": {"enabled": True, "max_area": 3000},
    })
    assert result["total_cells"] > 0, result
    assert session.get_results_path().exists()
    yield client, sid, out


VIDEO_FRAMES = 3


def make_timelapse(folder: Path, base: str = "V1", frames: int = VIDEO_FRAMES, cond: str = "c1") -> None:
    """A ``frames``-frame u16 time-lapse per channel, with the projection and
    video mask the video task saves (``_persist_video_artifacts``)."""
    rng = np.random.default_rng(11)
    stack = None
    for ch in CHANNELS:
        stack = rng.integers(0, 4000, (frames, *SHAPE)).astype(np.uint16)
        tifffile.imwrite(folder / cond / f"{base}_{ch}.tif", stack, photometric="minisblack")
    out = output_of(folder)
    (out / "projections" / cond).mkdir(parents=True, exist_ok=True)
    np.save(out / "projections" / cond / f"{base}_projection.npy", stack.max(axis=0).astype(np.float32))
    np.save(out / "masks" / cond / f"{base}_video_masks.npy", make_mask())


@pytest.fixture
def tiny_video_project(engine_client, tiny_files):
    """(client, session_id, output_dir): ``tiny_project`` plus the video ``c1/V1``."""
    make_timelapse(tiny_files)
    sid = open_project(engine_client, tiny_files)
    session = get_session_manager().find_session(sid)
    assert "V1" in session.conditions["c1"]["image_sets"], session.conditions["c1"]["image_sets"]
    yield engine_client, sid, output_of(tiny_files)


def make_tracked(n: int = 2) -> list[np.ndarray]:
    """``n`` tracked frames: the same three cells, relabelled to track ids 11..13."""
    frames = []
    for t in range(n):
        m = make_mask()
        m[m > 0] += 10
        m[0:4, 0:4] = 0 if t == 0 else 14  # a fourth track appears after frame 0
        frames.append(m)
    return frames


@pytest.fixture
def tiny_project_tracked(tiny_project):
    """``tiny_project`` with tracked masks for c1/A1 and c1/A2 in ``session.tracked_masks``."""
    client, sid, out = tiny_project
    session = get_session_manager().find_session(sid)
    a1, a2 = make_tracked(2)
    session.tracked_masks = {"c1": {"A1": a1, "A2": a2}}
    yield client, sid, out


@pytest.fixture
def tiny_project_signed_in(tiny_project):
    """``tiny_project`` with ``bob`` created by first-run setup and signed in."""
    client, sid, out = tiny_project
    r = client.post(f"{API}/auth/setup",
                    json={"username": ME, "email": "bob@example.com", "password": "correct-horse"})
    assert r.status_code == 200, r.text
    assert current.get_current_login() == ME
    yield client, sid, out


@pytest.fixture
def tiny_project_read_only(engine_client, tiny_files, holder):
    """Like ``tiny_project``, but the lock is held by another process (alice)."""
    out = output_of(tiny_files)
    holder(out, "alice")
    sid = open_project(engine_client, tiny_files)
    yield engine_client, sid, out


def stub_labels(shape=SHAPE) -> np.ndarray:
    """What ``stub_cellpose`` segments: two rectangles, unlike ``make_mask``
    (at 200x300: rows 20:50 x cols 200:230, and rows 120:160 x cols 30:70)."""
    h, w = shape
    m = np.zeros(shape, np.int32)
    m[h // 10:h // 4, 2 * w // 3:23 * w // 30] = 1
    m[3 * h // 5:4 * h // 5, w // 10:7 * w // 30] = 2
    return m


@pytest.fixture
def stub_cellpose(monkeypatch):
    """``CellposeEngine`` replaced by a CPU stub returning ``stub_labels()``
    for any input. ``stub.calls`` lists ``(model_type, input array)`` of
    every ``segment_single``, ``stub.engines`` the constructor's ``model_type`` and
    ``custom_model_path`` of every engine; ``stub.on_call(n)``, when set, runs before the
    n-th call (0-based) returns."""
    import types

    import cellquant.core.segmentation.cellpose_engine as ce

    stub = types.SimpleNamespace(calls=[], engines=[], labels=stub_labels, on_call=None)

    class StubEngine:
        def __init__(self, model_type="cpsam", use_gpu=True, batch_size=4, custom_model_path=None):
            self.model_type = model_type
            stub.engines.append({"model_type": model_type, "custom_model_path": custom_model_path})

        def segment_single(self, image, *args, **kwargs):
            img = np.asarray(image)
            stub.calls.append((self.model_type, img))
            if stub.on_call is not None:
                stub.on_call(len(stub.calls) - 1)
            m = stub_labels(img.shape[-2:])
            return types.SimpleNamespace(masks=m, n_cells=int(m.max()))

        def clear_gpu_memory(self):
            pass

    monkeypatch.setattr(ce, "CellposeEngine", StubEngine)
    return stub


@pytest.fixture
def holder():
    """Start another process holding a project's output folder: ``holder(out, "alice")``.

    Call it before scanning, or the scan holds the folder first.
    """
    procs = []

    def start(output_dir: Path, login: str = "alice"):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, str(CHILD), str(output_dir), login, "60"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        procs.append(proc)
        ready = threading.Event()

        def watch():
            for line in proc.stdout:
                if line.strip() == "ready":
                    ready.set()

        threading.Thread(target=watch, daemon=True).start()
        assert ready.wait(20), "child never took the project lock"
        return proc

    yield start
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        proc.stdout.close()
        proc.stderr.close()
