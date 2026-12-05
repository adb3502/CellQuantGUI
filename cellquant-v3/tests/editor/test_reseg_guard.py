"""A re-segmentation never silently overwrites masks edited in the editor.

The route asks first (409 listing the edited images); the worker re-checks
each image under the editor's commit lock before it writes, and writes in one
step so an open editor finds out (its commit gets a conflict)."""
import json
import threading
import time

import numpy as np
import pytest

from cellquant.api.dependencies import get_task_queue
from cellquant.editor import commit as commit_mod
from cellquant.editor import mask_writer
from cellquant.editor import state
from cellquant.editor.stale import EDITED_KEPT
from tests.editor.conftest import API, get_prepare, make_mask
from tests.editor.stale_helpers import (
    commit_edit, fingerprint, journal, last_run, mask_file, session_of, wait_task, write_journal,
)

SEG = {"model_type": "cpsam", "use_gpu": False, "diameter": 30.0, "segmentation_suffixes": ["GFP"]}


def run_seg(client, sid, **over):
    return client.post(f"{API}/segmentation/run", json={"session_id": sid, **SEG, **over})


def run_seg_and_wait(client, sid, **over):
    r = run_seg(client, sid, **over)
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "complete", task.error
    return task


def edited_a1() -> np.ndarray:
    m = make_mask()
    m[m == 2] = 0
    return m


def edit_c1_a1(client, sid, out):
    """An edit committed to c1/A1, a nuclear mask written for it, and a journal."""
    commit_edit(client, sid, out, "c1", "A1", edited_a1())
    np.save(mask_file(out, "c1", "A1", "_nuclear_masks.npy"), make_mask())
    write_journal(out, "c1", "A1")


def bytes_of(out, cond="c1", base="A1", suffix="_masks.npy"):
    p = mask_file(out, cond, base, suffix)
    return p.read_bytes() if p.exists() else None


def n_tasks():
    return len(get_task_queue()._tasks)


def test_segmentation_with_edited_images_requires_a_choice(tiny_project):
    client, sid, out = tiny_project
    edit_c1_a1(client, sid, out)
    before = n_tasks()
    r = run_seg(client, sid)
    assert r.status_code == 409
    assert r.json() == {"detail": "edited_masks", "edited_count": 1,
                        "edited": [{"condition": "c1", "base_name": "A1"}]}
    assert n_tasks() == before


def test_segmentation_skip_leaves_edited_masks_untouched(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    edit_c1_a1(client, sid, out)
    before = bytes_of(out), bytes_of(out, suffix="_nuclear_masks.npy"), journal(out, "c1", "A1").read_bytes()
    task = run_seg_and_wait(client, sid, edited="skip")
    after = bytes_of(out), bytes_of(out, suffix="_nuclear_masks.npy"), journal(out, "c1", "A1").read_bytes()
    assert after == before
    assert ("c1", "A1") in state.edited_items(session_of(sid), {"cell"})
    assert np.array_equal(np.load(mask_file(out, "c1", "A2")), stub_cellpose.labels())
    assert np.array_equal(np.load(mask_file(out, "c2", "A1")), stub_cellpose.labels())
    assert last_run(out, "segmentation")["images"]["c1/A1"] == {"model": EDITED_KEPT}
    assert np.array_equal(session_of(sid).masks["c1"]["A1"], edited_a1())   # quantification sees the edit
    assert task.result["images_processed"] == 4


def test_segmentation_overwrite_clears_edited_flag_and_journal(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    edit_c1_a1(client, sid, out)
    theirs = write_journal(out, "c1", "A1", "%53aini%20%4Cab")
    video_journal = write_journal(out, "c1", "A1", "%42ob", "_video_masks.npy")
    run_seg_and_wait(client, sid, edited="overwrite")
    assert np.array_equal(np.load(mask_file(out, "c1", "A1")), stub_cellpose.labels())
    assert np.array_equal(np.load(mask_file(out, "c1", "A1", "_nuclear_masks.npy")), stub_cellpose.labels())
    assert state.edited_items(session_of(sid), {"cell", "nuclear"}) == []
    assert not journal(out, "c1", "A1").exists() and not theirs.exists()
    assert video_journal.exists()                      # another mask's journal
    # Not remembered: the next edit asks again.
    commit_edit(client, sid, out, "c2", "A2", edited_a1())
    assert run_seg(client, sid).status_code == 409


def test_segmentation_without_edited_images_unchanged(tiny_project, stub_cellpose, monkeypatch):
    client, sid, out = tiny_project
    queue = get_task_queue()
    submitted = []
    real_submit = queue.submit

    def spy(**kw):
        submitted.append(kw["seg_params"])
        return real_submit(**kw)

    monkeypatch.setattr(queue, "submit", spy)
    r = run_seg(client, sid)
    assert r.status_code == 200
    wait_task(r.json()["task_id"])
    assert "edited" not in submitted[0] and "overwrite_edited" not in submitted[0]
    r = run_seg(client, sid, edited="skip")             # an answer nobody asked for changes nothing
    assert r.status_code == 200
    wait_task(r.json()["task_id"])
    assert "edited" not in submitted[1]


def test_a_pending_mark_a_journal_alone_and_skip_existing(tiny_project):
    client, sid, out = tiny_project
    state.begin_save(session_of(sid), "cell", "c2", "A2", "bob")        # a save that may have replaced it
    write_journal(out, "c1", "A2", "%41lice")                           # unsaved edits only
    r = run_seg(client, sid)
    assert r.status_code == 409
    assert r.json()["edited"] == [{"condition": "c1", "base_name": "A2"}, {"condition": "c2", "base_name": "A2"}]
    # Images skip_existing passes over are not asked about.
    np.save(mask_file(out, "c1", "A2"), make_mask())
    np.save(mask_file(out, "c2", "A2"), make_mask())
    r = run_seg(client, sid, skip_existing=True)
    assert r.status_code == 200, r.text
    wait_task(r.json()["task_id"])


def test_corrupt_state_is_never_safe_to_overwrite(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    path = out / "editor" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"version": 1, "edited": {"cell": {"c1": {"A1"')     # torn
    r = run_seg(client, sid)
    assert r.status_code == 409 and r.json()["edited_count"] == 4
    before = {(c, b): bytes_of(out, c, b) for c in ("c1", "c2") for b in ("A1", "A2")}
    run_seg_and_wait(client, sid, edited="skip")
    assert {(c, b): bytes_of(out, c, b) for c in ("c1", "c2") for b in ("A1", "A2")} == before
    assert path.read_bytes().startswith(b'{"version": 1, "edited": {"cell": {"c1"')


def test_the_worker_keeps_an_image_edited_after_the_run_was_confirmed(tiny_project, stub_cellpose):
    """The route saw nothing edited; an edit saved while the image is being
    segmented is still kept (the worker re-checks under the commit lock)."""
    client, sid, out = tiny_project
    session = session_of(sid)
    before = bytes_of(out)

    def edit_now(n):
        if n == 0:   # c1/A1 is being segmented
            state.mark_saved(session, "cell", "c1", "A1", "bob")

    stub_cellpose.on_call = edit_now
    task = run_seg_and_wait(client, sid)
    assert bytes_of(out) == before
    assert last_run(out, "segmentation")["images"]["c1/A1"] == {"model": EDITED_KEPT}
    assert np.array_equal(np.load(mask_file(out, "c1", "A2")), stub_cellpose.labels())


def test_overwrite_covers_only_the_images_listed_when_confirmed(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    edit_c1_a1(client, sid, out)
    session = session_of(sid)
    c2_before = bytes_of(out, "c2", "A1")

    def edit_now(n):
        if n == 0:
            state.mark_saved(session, "cell", "c2", "A1", "bob")        # after the person confirmed

    stub_cellpose.on_call = edit_now
    run_seg_and_wait(client, sid, edited="overwrite")
    assert np.array_equal(np.load(mask_file(out, "c1", "A1")), stub_cellpose.labels())
    assert bytes_of(out, "c2", "A1") == c2_before


def test_the_writer_waits_for_the_editors_commit_lock(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    target = mask_file(out, "c1", "A2")
    lock = commit_mod._target_lock(target)
    lock.acquire()
    try:
        r = run_seg(client, sid)
        assert r.status_code == 200
        deadline = time.monotonic() + 10
        while len(stub_cellpose.calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.5)
        assert not target.exists()                       # held at the lock
    finally:
        lock.release()
    wait_task(r.json()["task_id"])
    assert np.array_equal(np.load(target), stub_cellpose.labels())


def test_an_open_editor_finds_out_about_a_resegmentation(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c2", "A1")["mask_fingerprint"]      # opened, not yet edited
    run_seg_and_wait(client, sid)
    mask = mask_file(out, "c2", "A1")
    tmp = mask.with_name(f".{mask.name}.cq-4242-0123456789abcdef.tmp")
    with open(tmp, "wb") as f:
        np.save(f, edited_a1())
    r = client.post(f"{API}/editor/{sid}/commit", json={
        "condition": "c2", "base_name": "A1", "kind": "cell", "tmp_name": tmp.name,
        "base_fingerprint": fp0, "force": False})
    assert r.status_code == 409 and r.json()["current"] == fingerprint(mask)
    assert np.array_equal(np.load(mask), stub_cellpose.labels())


def test_segmentation_writes_each_mask_in_one_step(tiny_project, stub_cellpose, monkeypatch):
    client, sid, out = tiny_project
    real_save = np.save

    def no_in_place(file, arr, *a, **kw):
        if isinstance(file, (str, bytes)) or hasattr(file, "__fspath__"):
            if str(file).endswith("_masks.npy"):
                raise AssertionError(f"mask written in place: {file}")
        return real_save(file, arr, *a, **kw)

    monkeypatch.setattr(np, "save", no_in_place)
    run_seg_and_wait(client, sid)
    assert np.array_equal(np.load(mask_file(out, "c2", "A2")), stub_cellpose.labels())


# ── hand edits outside the desktop editor ─────────────────────────


def test_a_hand_edit_takes_the_lock_and_marks_the_edit(tiny_project, monkeypatch):
    """A mask written by hand outside the editor's commit (the web mask tools did
    this until they were removed with the old editor paths)."""
    client, sid, out = tiny_project
    taken = []
    real_lock = mask_writer._target_lock

    def spy(path):
        taken.append(path)
        return real_lock(path)

    monkeypatch.setattr(mask_writer, "_target_lock", spy)
    fp0 = fingerprint(mask_file(out, "c1", "A1"))
    mask_writer.write_hand_edit(session_of(sid), "c1", "A1", make_mask(), "bob")
    assert taken == [mask_file(out, "c1", "A1")]
    st = state.load_state(session_of(sid))
    assert "A1" in st.edited["cell"]["c1"] and "A1" in st.stale["cell"]["c1"]
    assert "pending" not in st.edited["cell"]["c1"]["A1"]
    assert fingerprint(mask_file(out, "c1", "A1")) != fp0          # an open editor finds out
    assert np.array_equal(np.load(mask_file(out, "c1", "A1")), make_mask())


def test_the_page_can_ask_first_with_a_get(tiny_project):
    """GET /segmentation/edited answers what the run's 409 would, with 200, so the page's usual path
    never logs an error; with skip_existing every image keeps its mask and nothing is listed."""
    client, sid, out = tiny_project
    assert client.get(f"{API}/segmentation/edited/{sid}").json() == {
        "detail": "edited_masks", "edited_count": 0, "edited": []}
    edit_c1_a1(client, sid, out)
    before = n_tasks()
    r = client.get(f"{API}/segmentation/edited/{sid}")
    assert r.status_code == 200
    assert r.json() == run_seg(client, sid).json() == {
        "detail": "edited_masks", "edited_count": 1, "edited": [{"condition": "c1", "base_name": "A1"}]}
    assert client.get(f"{API}/segmentation/edited/{sid}", params={"skip_existing": True}).json()["edited_count"] == 0
    assert n_tasks() == before
