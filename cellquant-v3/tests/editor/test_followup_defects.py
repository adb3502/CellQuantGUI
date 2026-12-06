"""Task 10 follow-ups: a cancelled task is "cancelled"; a run that measures no
cell does not leave the old table; mask files are not image sets; the cell
flags' status adapter."""
import json
import threading
import types

import numpy as np
import pytest

from cellquant.api.dependencies import get_task_queue
from cellquant.editor import stale as stale_mod
from cellquant.editor import state
from cellquant.tasks import frames
from cellquant.tasks.queue import TaskQueue
from tests.editor.conftest import API, make_mask
from tests.editor.stale_helpers import (
    QUANT_BODY, a2_mask, add_a2_masks, commit_edit, last_run, mask_file, run_quant, session_of, stale,
    wait_task,
)


def without(labels, cid):
    m = labels.copy()
    m[m == cid] = 0
    return m


@pytest.fixture
def quantified(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid)
    return client, sid, out


def start_quant(client, sid):
    r = client.post(f"{API}/quantification/run", json={"session_id": sid, **QUANT_BODY})
    assert r.status_code == 200, r.text
    return wait_task(r.json()["task_id"])


def cancel_running(task_type):
    for task in list(get_task_queue()._tasks.values()):
        if task.task_type == task_type and task.status == "running":
            get_task_queue().cancel_task(task.id)


# ── a cancelled task ────────────────────────────────────────────


def test_a_task_cancelled_while_it_works_ends_cancelled_not_complete():
    queue = TaskQueue(max_workers=1)
    started, release = threading.Event(), threading.Event()
    messages = []
    queue.register_ws_callback("s", messages.append)

    def work(task):
        started.set()
        release.wait(5)
        return {"total_cells": 3}

    tid = queue.submit("s", "quantification", work)
    assert started.wait(5)
    assert queue.cancel_task(tid)
    task = queue.get_task(tid)
    assert task.completed_at is None          # still working: not settled yet
    release.set()
    deadline = threading.Event()
    for _ in range(250):
        if task.completed_at is not None:
            break
        deadline.wait(0.02)
    assert task.status == "cancelled" and task.completed_at is not None
    assert messages[-1]["status"] == "cancelled" and "data" not in messages[-1]


def test_a_cancelled_quantification_changes_nothing(quantified, monkeypatch):
    client, sid, out = quantified
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    results = out / "results" / "ctcf_results.parquet"
    manifest = out / "results" / "per_image" / "manifest.json"
    before = results.read_bytes(), manifest.read_bytes()
    original = frames.FrameStore.write_frame

    def cancel(self, name, df):
        cancel_running("quantification")
        return original(self, name, df)

    monkeypatch.setattr(frames.FrameStore, "write_frame", cancel)
    task = start_quant(client, sid)
    assert task.status == "cancelled" and task.result.get("cancelled") is True
    assert (results.read_bytes(), manifest.read_bytes()) == before
    assert last_run(out)["cancelled"] is True and last_run(out)["images"] == {}
    s = stale(client, sid)
    assert [(i["condition"], i["base_name"]) for i in s["ctcf"]] == [("c1", "A1")]   # marks untouched
    assert s["ctcf_update"] == "partial"      # the finished run's settings and frames still apply


def test_a_cancelled_segmentation_is_recorded_as_cancelled(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    stub_cellpose.on_call = lambda n: cancel_running("segmentation") if n == 0 else None
    r = client.post(f"{API}/segmentation/run", json={
        "session_id": sid, "model_type": "cpsam", "use_gpu": False, "segmentation_suffixes": ["GFP"]})
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "cancelled"
    assert last_run(out, "segmentation")["cancelled"] is True


# ── a run that measures no cell ─────────────────────────────────


def test_a_run_that_measures_no_cell_refuses_and_sets_the_old_table_aside(quantified):
    client, sid, out = quantified
    old = (out / "results" / "ctcf_results.parquet").read_bytes()
    for c in ("c1", "c2"):
        for b in ("A1", "A2"):
            np.save(mask_file(out, c, b), np.zeros((200, 300), np.int32))
    session_of(sid).masks.clear()
    task = start_quant(client, sid)
    assert task.status == "error"
    assert "No cell was measured in any of the 4 image(s)" in task.message
    results = out / "results"
    assert not (results / "ctcf_results.parquet").exists()
    assert not (results / "cellquant_results.csv").exists()
    aside = sorted(p.name for p in results.glob("ctcf_results.parquet.superseded-*"))
    assert len(aside) == 1 and (results / aside[0]).read_bytes() == old
    assert aside[0] in task.message
    assert session_of(sid).results_df is None
    assert last_run(out)["no_rows"] is True


# ── mask files are not image sets ───────────────────────────────


def test_nuclear_and_video_mask_files_are_not_image_sets(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    np.save(mask_file(out, "c1", "A1", "_nuclear_masks.npy"), make_mask())
    np.save(mask_file(out, "c2", "A2", "_video_masks.npy"), make_mask())
    session_of(sid).masks.clear()
    run_quant(client, sid)
    assert sorted(last_run(out)["images"]) == ["c1/A1", "c1/A2", "c2/A1", "c2/A2"]
    assert {c: sorted(m) for c, m in session_of(sid).masks.items()} == {"c1": ["A1", "A2"], "c2": ["A1", "A2"]}
    status = client.get(f"{API}/segmentation/masks/status/{sid}").json()
    assert {c["name"]: c["base_names"] for c in status["conditions"]} == {"c1": ["A1", "A2"], "c2": ["A1", "A2"]}
    assert status["total_masks"] == 4


def test_an_image_set_really_named_like_a_mask_kind_is_kept(tmp_path):
    from cellquant.tasks.worker import saved_cell_masks

    for name in ("A1_masks.npy", "A1_nuclear_masks.npy", "B_video_masks.npy", "B_masks.npy"):
        np.save(tmp_path / name, np.zeros((2, 2), np.int32))
    session = types.SimpleNamespace(conditions={"c": {"image_sets": {"A1": {}, "B_video": {}}}})
    assert [b for b, _ in saved_cell_masks(session, "c", tmp_path)] == ["A1", "B", "B_video"]


# ── the cell flags' status adapter ──────────────────────────────


KEYS = {"quantified", "stale", "n_measured", "reason"}


def test_flags_status_is_exactly_the_four_keys_for_every_reason(quantified):
    client, sid, out = quantified
    session = session_of(sid)
    assert stale_mod.flags_status(session, "c1", "A1") == \
        {"quantified": True, "stale": False, "n_measured": 3, "reason": None}
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    state.begin_save(session, "cell", "c2", "A1", "bob")
    np.save(mask_file(out, "c2", "A2"), np.flipud(a2_mask()))
    got = {(c, b): stale_mod.flags_status(session, c, b) for c in ("c1", "c2") for b in ("A1", "A2")}
    assert all(set(v) == KEYS for v in got.values())
    assert {k: v["reason"] for k, v in got.items()} == {
        ("c1", "A1"): "edited", ("c1", "A2"): None, ("c2", "A1"): "edit_pending", ("c2", "A2"): "mask_changed"}
    assert got[("c1", "A1")] == {"quantified": True, "stale": True, "n_measured": 3, "reason": "edited"}
    (out / "editor" / "state.json").write_bytes(b"\x00garbage")
    assert stale_mod.flags_status(session, "c1", "A2") == \
        {"quantified": True, "stale": True, "n_measured": 5, "reason": "state_unreadable"}


def test_flags_status_all_cells_rejected_is_quantified_with_none_measured(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    # A1's cells are 1200-3200 px: all rejected; A2 keeps its 4000 px cell.
    run_quant(client, sid, qc_filters={"enabled": True, "remove_border_objects": True, "min_area": 3300})
    assert stale_mod.flags_status(session_of(sid), "c1", "A1") == \
        {"quantified": True, "stale": False, "n_measured": 0, "reason": None}
    assert stale_mod.flags_status(session_of(sid), "c1", "A2") == \
        {"quantified": True, "stale": False, "n_measured": 1, "reason": None}
    session_of(sid).conditions["c1"]["image_sets"]["A9"] = {}
    assert stale_mod.flags_status(session_of(sid), "c1", "A9") == \
        {"quantified": False, "stale": False, "n_measured": 0, "reason": None}
