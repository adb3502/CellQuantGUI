"""Helpers for the stale-results / partial-update / re-segmentation-guard tests.

The tiny project (see ``conftest``) has a 3-cell mask for A1 in both
conditions; ``add_a2_masks`` gives A2 five cells too, so every image has rows
and the per-condition outlier step sees enough cells to flag one.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from cellquant.api.dependencies import get_session_manager, get_task_queue
from tests.editor.conftest import API

QUANT_BODY = {
    "background_method": "auto",
    "marker_suffixes": ["GFP"],
    "marker_names": ["GFP"],
    "mitochondrial_markers": [],
    "outlier_threshold": 3.5,
    "use_gpu": False,
}


def a2_mask() -> np.ndarray:
    m = np.zeros((200, 300), np.int32)
    m[20:60, 20:70] = 1        # 2000 px
    m[20:60, 100:148] = 2      # 1920
    m[100:140, 20:72] = 3      # 2080
    m[100:140, 100:150] = 4    # 2000
    m[150:190, 150:250] = 5    # 4000: the area outlier
    return m


def session_of(sid):
    return get_session_manager().find_session(sid)


def mask_file(out: Path, cond: str, base: str, suffix: str = "_masks.npy") -> Path:
    return out / "masks" / cond / f"{base}{suffix}"


def add_a2_masks(out: Path, sid: str) -> None:
    session = session_of(sid)
    for cond in ("c1", "c2"):
        np.save(mask_file(out, cond, "A2"), a2_mask())
    # The session reads every mask from disk on its first quantification.
    session.masks.clear()


def wait_task(task_id: str, timeout: float = 120.0):
    queue = get_task_queue()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = queue.get_task(task_id)
        if task is not None and task.status in ("complete", "error", "cancelled"):
            if task.completed_at is not None:
                return task
        time.sleep(0.02)
    raise AssertionError(f"task {task_id} did not finish")


SUFFIX = {"cell": "_masks.npy", "nuclear": "_nuclear_masks.npy", "video": "_video_masks.npy"}


def fingerprint(path: Path):
    if not path.exists():
        return None
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def commit_edit(client, sid, out: Path, cond: str, base: str, labels, kind: str = "cell"):
    """Save ``labels`` as the editor does: a temp file beside the mask, then the commit route."""
    mask = mask_file(out, cond, base, SUFFIX[kind])
    mask.parent.mkdir(parents=True, exist_ok=True)
    tmp = mask.with_name(f".{mask.name}.cq-4242-0123456789abcdef.tmp")
    with open(tmp, "wb") as f:
        np.save(f, labels)
    r = client.post(f"{API}/editor/{sid}/commit", json={
        "condition": cond, "base_name": base, "kind": kind, "tmp_name": tmp.name,
        "base_fingerprint": fingerprint(mask), "force": False})
    assert r.status_code == 200, r.text
    return r.json()


def journal(out: Path, cond: str, base: str, tag: str = "%42ob", suffix: str = "_masks.npy") -> Path:
    mask = mask_file(out, cond, base, suffix)
    return mask.parent / ".edits" / f"{mask.name}.{tag}.cqj"


def write_journal(out: Path, cond: str, base: str, tag: str = "%42ob", suffix: str = "_masks.npy") -> Path:
    path = journal(out, cond, base, tag, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"CQJ1 journal of unsaved edits")
    return path


def stale(client, sid) -> dict:
    r = client.get(f"{API}/editor/{sid}/stale")
    assert r.status_code == 200, r.text
    return r.json()


def run_update(client, sid, route: str = "quantification"):
    r = client.post(f"{API}/{route}/update", json={"session_id": sid})
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "complete", task.error
    return task


def last_run(out: Path, kind: str = "quantification") -> dict:
    import json
    runs = json.loads((out / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]
    return [r for r in runs if r.get("kind") == kind][-1]


def manifest(out: Path, sub: str = "per_image") -> dict:
    import json
    return json.loads((out / "results" / sub / "manifest.json").read_text(encoding="utf-8"))


def run_quant(client, sid, **over):
    body = {"session_id": sid, **QUANT_BODY, **over}
    r = client.post(f"{API}/quantification/run", json=body)
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "complete", task.error
    return session_of(sid).results_df.copy()
