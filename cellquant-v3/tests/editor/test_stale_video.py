"""Video traces after ROI edits: stale, updated from the saved ROIs, never re-segmented over."""
import types

import numpy as np
import pandas as pd
import pytest
import tifffile

from cellquant.tasks.queue import TaskInfo
from cellquant.tasks.worker import run_video_task
from tests.editor.conftest import API, open_project, output_of
from tests.editor.stale_helpers import (
    commit_edit, fingerprint, last_run, manifest, mask_file, session_of, stale, wait_task,
)

VIDEO = {"mode": "static_roi", "baseline_fraction": 0.25, "interval_s": 0.5, "projection": "max"}
SHAPE = (40, 60)


def write_videos(folder):
    """Two conditions x two recordings, 12 frames each; cells brighten after frame 4."""
    for ci, cond in enumerate(("c1", "c2")):
        (folder / cond).mkdir(parents=True)
        for bi, base in enumerate(("A1", "A2")):
            for ch in ("DAPI", "GFP"):
                t = np.arange(12)[:, None, None]
                stack = np.full((12, *SHAPE), 100.0) + ((t * 7 + ci * 3 + bi) % 5)
                stack[4:, 4:10, 40:46] += 300 + 50 * bi
                stack[6:, 24:32, 6:14] += 200 + 20 * ci
                tifffile.imwrite(folder / cond / f"{base}_{ch}.tif", stack.astype(np.uint16))


@pytest.fixture
def video_project(engine_client, tmp_path, stub_cellpose):
    folder = tmp_path / "Saini Lab" / "video plate"
    write_videos(folder)
    output_of(folder).mkdir(parents=True)
    sid = open_project(engine_client, folder)
    r = engine_client.post(f"{API}/video/run", json={"session_id": sid, **VIDEO})
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "complete", task.error
    return engine_client, sid, output_of(folder)


def full_run_with_saved_masks(session):
    """The reference: a full video run over the saved ROIs, every video recomputed."""
    q = types.SimpleNamespace(update_progress=lambda *a, **k: None)
    run_video_task(TaskInfo(id="ref", session_id=session.id, task_type="video", status="running"),
                   q, session, dict(last_run(output_dir(session), "video")["params"]), use_saved_masks=True)
    return session.traces_df.copy(), session.trace_summary_df.copy()


def output_dir(session):
    return session.directory


def roi_edit(out, cond, base):
    m = np.load(mask_file(out, cond, base, "_video_masks.npy"))
    m[m == 2] = 0
    m[30:36, 30:38] = 3
    return m


def test_video_update_equals_full_run_with_saved_masks(video_project, stub_cellpose):
    client, sid, out = video_project
    commit_edit(client, sid, out, "c1", "A2", roi_edit(out, "c1", "A2"), kind="video")
    s = stale(client, sid)
    assert s["video"] == [{"condition": "c1", "base_name": "A2"}] and s["video_update"] == "partial"
    n_seg = len(stub_cellpose.calls)

    r = client.post(f"{API}/video/update", json={"session_id": sid})
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "complete", task.error
    assert len(stub_cellpose.calls) == n_seg                   # nothing segmented
    session = session_of(sid)
    traces, summary = session.traces_df.copy(), session.trace_summary_df.copy()
    rec = last_run(out, "video")
    assert rec["videos"] == ["c1/A2"] and sorted(rec["reused"]) == ["c1/A1", "c2/A1", "c2/A2"]
    assert stale(client, sid)["video"] == []
    assert sorted(traces[(traces.Condition == "c1") & (traces.ImageSet == "A2")].CellID.unique()) == [1, 3]
    pd.testing.assert_frame_equal(pd.read_parquet(out / "results" / "video_traces.parquet"), traces)

    ref_traces, ref_summary = full_run_with_saved_masks(session)
    pd.testing.assert_frame_equal(traces, ref_traces, check_exact=True)
    pd.testing.assert_frame_equal(summary, ref_summary, check_exact=True)


def test_video_rerun_never_resegments_edited_rois(video_project, stub_cellpose):
    client, sid, out = video_project
    edited = roi_edit(out, "c2", "A1")
    commit_edit(client, sid, out, "c2", "A1", edited, kind="video")
    path = mask_file(out, "c2", "A1", "_video_masks.npy")
    before = path.read_bytes()
    r = client.post(f"{API}/video/run", json={"session_id": sid, **VIDEO})
    assert r.status_code == 200
    assert wait_task(r.json()["task_id"]).status == "complete"
    assert path.read_bytes() == before
    traces = session_of(sid).traces_df
    assert sorted(traces[(traces.Condition == "c2") & (traces.ImageSet == "A1")].CellID.unique()) == [1, 3]
    assert manifest(out, "video_per_video")["images"]["c2"]["A1"]["mask_fp"] == fingerprint(path)


def test_video_update_without_a_recorded_run_is_409(tiny_project):
    client, sid, out = tiny_project
    commit_edit(client, sid, out, "c1", "A1", np.ones((200, 300), np.int32), kind="video")
    assert stale(client, sid)["video_update"] == "unavailable"
    r = client.post(f"{API}/video/update", json={"session_id": sid})
    assert r.status_code == 409 and "video analysis once" in r.json()["detail"]
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 409 and r.json()["detail"] == "Nothing to update"
