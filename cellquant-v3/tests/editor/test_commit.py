"""The editor's save: the engine commits a temp mask written by the desktop
app's Rust core, atomically, under the project's read-only guard.

The Rust core writes ``.<mask file>.cq-<pid>-<16 hex>.tmp`` beside the mask; these
tests write that file themselves with ``np.save``.
"""
import asyncio
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cellquant.api.app import create_app
from cellquant.api.dependencies import get_session_manager
from cellquant.auth import database
from cellquant.editor import commit as commit_mod
from cellquant.editor.state import load_state
from tests.editor.conftest import API, ME, get_prepare, make_mask

CONFLICT = "The mask was changed outside the editor since it was opened"


def session_of(sid):
    return get_session_manager().find_session(sid)


def mask_path(out: Path, cond="c1", base="A1", suffix="_masks.npy") -> Path:
    return out / "masks" / cond / f"{base}{suffix}"


def tmp_for(mask: Path, pid: int = 4242, random: str = "0123456789abcdef") -> Path:
    return mask.with_name(f".{mask.name}.cq-{pid}-{random}.tmp")


def write_tmp(mask: Path, arr: np.ndarray, pid: int = 4242) -> Path:
    tmp = tmp_for(mask, pid)
    with open(tmp, "wb") as f:  # np.save on a path would append ".npy"
        np.save(f, arr)
    return tmp


def fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def edited_mask() -> np.ndarray:
    m = make_mask()
    m[m == 2] = 0  # cell 2 deleted in the editor
    return m


def commit(client, sid, *, cond="c1", base="A1", kind="cell", tmp_name, base_fingerprint, force=False):
    return client.post(f"{API}/editor/{sid}/commit", json={
        "condition": cond, "base_name": base, "kind": kind, "tmp_name": tmp_name,
        "base_fingerprint": base_fingerprint, "force": force,
    })


def rewrite_later(path: Path, arr: np.ndarray) -> None:
    """Replace ``path`` the way a re-segmentation does, with a new mtime."""
    before = path.stat().st_mtime_ns
    while True:
        np.save(path, arr)
        if path.stat().st_mtime_ns != before:
            return
        time.sleep(0.01)


def test_commit_replaces_mask_atomically_and_reloads_session(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp_content = edited_mask()
    tmp = write_tmp(mask, tmp_content)
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 200, r.text
    session = session_of(sid)
    assert np.array_equal(session.masks["c1"]["A1"], tmp_content) and not tmp.exists()
    assert np.array_equal(np.load(mask), tmp_content)
    body = r.json()
    assert body["fingerprint"] == fingerprint(mask)
    assert body["n_cells"] == 2
    assert body["saved_at"]


def test_the_committed_mask_has_the_temp_files_size_and_mtime(tiny_project):
    # The desktop app's crash marker (journal op 4) and its lost-answer guard
    # both take "the mask is the temp file we wrote" from (size, mtime_ns).
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp = write_tmp(mask, edited_mask())
    os.utime(tmp, ns=(1_700_000_000_123_456_700, 1_700_000_000_123_456_700))
    written = os.stat(tmp)
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 200, r.text
    now = os.stat(mask)
    assert (now.st_size, now.st_mtime_ns) == (written.st_size, written.st_mtime_ns)
    assert r.json()["fingerprint"] == {"size": written.st_size, "mtime_ns": written.st_mtime_ns}


def test_commit_read_only_is_423_and_file_untouched(tiny_project_read_only):
    client, sid, out = tiny_project_read_only
    mask = mask_path(out)
    mask_bytes = lambda: mask.read_bytes()  # noqa: E731
    before = mask_bytes()
    fp0 = fingerprint(mask)
    r = commit(client, sid, tmp_name=tmp_for(mask).name, base_fingerprint=fp0)
    assert r.status_code == 423 and mask_bytes() == before
    assert not (out / "editor").exists(), "a read-only session writes no editor state"


def test_commit_conflict_409_when_mask_changed(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp = write_tmp(mask, edited_mask())
    resegmented = make_mask()
    resegmented[resegmented == 1] = 7
    rewrite_later(mask, resegmented)
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 409 and r.json()["current"] == fingerprint(mask) and tmp.exists()
    assert r.json()["detail"] == CONFLICT
    assert np.array_equal(np.load(mask), resegmented), "the other side is kept"


def test_commit_conflict_when_a_mask_appeared_since_opening(tiny_project):
    client, sid, out = tiny_project
    nuclear = mask_path(out, suffix="_nuclear_masks.npy")
    assert not nuclear.exists()
    tmp = write_tmp(nuclear, make_mask())
    np.save(nuclear, make_mask() * 2)  # written by someone else after the editor opened
    r = commit(client, sid, kind="nuclear", tmp_name=tmp.name, base_fingerprint=None)
    assert r.status_code == 409 and r.json()["current"] == fingerprint(nuclear)


def test_commit_force_overwrites(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp_content = edited_mask()
    tmp = write_tmp(mask, tmp_content)
    rewrite_later(mask, make_mask() * 3)
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0, force=True).status_code == 200
    assert np.array_equal(np.load(mask), tmp_content)


def test_commit_rejects_tmp_outside_mask_folder(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    # Files that exist, so only the name can be the reason.
    (out / "x.cq-1.tmp").write_bytes(b"x")
    write_tmp(mask_path(out, base="A2"), make_mask())  # another image's temp file
    for bad in ("..\\x.cq-1.tmp", "C:\\x.cq-1.tmp", "x.npy", "../x.cq-1.tmp",
                ".A2_masks.npy.cq-4242-0123456789abcdef.tmp", ".A1_masks.npy.cq-.tmp", ".A1_masks.npy.cq-1.tmp.npy",
                ".A1_masks.npy.cq-4242.tmp",  # the old name, with no random part
                ".A1_masks.npy.cq-4242-0123456789ABCDEF.tmp", ".A1_masks.npy.cq-4242-0123.tmp",
                str(tmp_for(mask))):
        assert commit(client, sid, tmp_name=bad, base_fingerprint=fp0).status_code == 400, bad
    # The right name, but no such file.
    assert commit(client, sid, tmp_name=tmp_for(mask, 99).name, base_fingerprint=fp0).status_code == 400
    assert mask.read_bytes() == before


def test_commit_refuses_a_hard_linked_tmp(tiny_project):
    """A temp file with another name (a hard link someone kept) could change the mask after the commit."""
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    tmp = write_tmp(mask, edited_mask())
    os.link(tmp, out / "kept elsewhere.npy")
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 400 and "hard link" in r.json()["detail"]
    assert mask.read_bytes() == before


def test_commit_refuses_a_junction_at_the_tmp_name(tiny_project, tmp_path):
    """A junction (a reparse point any user can make) is never taken for the temp file."""
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    tmp = tmp_for(mask)
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(tmp), str(elsewhere)], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout + made.stderr
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0, force=True)
    assert r.status_code == 400 and "link" in r.json()["detail"]
    assert mask.read_bytes() == before and elsewhere.is_dir()


def test_commit_refuses_a_symlink_at_the_tmp_name(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    target = out / "planted.npy"
    with open(target, "wb") as f:
        np.save(f, edited_mask())
    try:
        os.symlink(target, tmp_for(mask))
    except OSError as exc:  # needs SeCreateSymbolicLinkPrivilege or Developer Mode
        pytest.skip(f"this account cannot create symbolic links: {exc}")
    r = commit(client, sid, tmp_name=tmp_for(mask).name, base_fingerprint=fp0, force=True)
    assert r.status_code == 400 and "link" in r.json()["detail"]
    assert mask.read_bytes() == before


def test_state_temp_file_is_created_exclusively(tmp_path, monkeypatch):
    """The state writer never opens an existing file: with its random name forced onto one, it fails."""
    from cellquant.editor import state

    session = _Session(tmp_path)
    (tmp_path / "editor").mkdir()
    monkeypatch.setattr(state.secrets, "token_hex", lambda n: "0" * (2 * n))
    planted = tmp_path / "editor" / f"state.json.tmp-{os.getpid()}-{'0' * 16}"
    planted.write_text("someone's file")
    with pytest.raises(FileExistsError):
        state.mark_saved(session, "cell", "c1", "A1", "bob")
    assert planted.read_text() == "someone's file"
    monkeypatch.undo()
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    assert "A1" in state.load_state(session).edited["cell"]["c1"]


def test_commit_rejects_a_tmp_that_is_not_a_mask(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    for content in (np.zeros((200, 300), np.float32), np.zeros((10, 10), np.int32), np.zeros((2, 200, 300), np.int32)):
        tmp = write_tmp(mask, content)
        r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
        assert r.status_code == 400, content.shape
    tmp_for(mask).write_bytes(b"not a npy")
    assert commit(client, sid, tmp_name=tmp_for(mask).name, base_fingerprint=fp0).status_code == 400
    assert mask.read_bytes() == before


def test_commit_tracked_is_400(tiny_project):
    client, sid, out = tiny_project
    r = commit(client, sid, kind="tracked", tmp_name=tmp_for(mask_path(out)).name, base_fingerprint=None)
    assert r.status_code == 400 and r.json()["detail"] == "Tracked masks are view-only"


def test_commit_marks_edited_and_stale(tiny_project):
    client, sid, out = tiny_project
    login = ME
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200
    session = session_of(sid)
    s = load_state(session)
    assert "A1" in s.edited["cell"]["c1"] and "A1" in s.stale["cell"]["c1"] and s.edited["cell"]["c1"]["A1"]["by"] == login
    assert s.edited["cell"]["c1"]["A1"]["at"]
    raw = (out / "editor" / "state.json").read_text()
    assert '"version": 1' in raw.replace("\n", " ").replace("  ", " ") or '"version":1' in raw
    assert not [p for p in (out / "editor").iterdir() if p.name != "state.json"], "no temp file left"


def test_commit_nuclear_and_video_reload_what_quantification_reads(tiny_project):
    client, sid, out = tiny_project
    session = session_of(sid)
    nuclear = mask_path(out, suffix="_nuclear_masks.npy")
    tmp = write_tmp(nuclear, make_mask())
    assert commit(client, sid, kind="nuclear", tmp_name=tmp.name, base_fingerprint=None).status_code == 200
    assert np.array_equal(np.load(nuclear), make_mask())
    assert "A1" not in session.masks.get("c1", {}), "a nuclear mask is not held in memory"

    video = mask_path(out, suffix="_video_masks.npy")
    tmp = write_tmp(video, edited_mask())
    r = commit(client, sid, kind="video", tmp_name=tmp.name, base_fingerprint=None)
    assert r.status_code == 200, r.text
    assert np.array_equal(session.video_masks["c1"]["A1"], edited_mask())
    s = load_state(session)
    assert "A1" in s.edited["nuclear"]["c1"] and "A1" in s.stale["video"]["c1"]


def test_commit_logs_activity_for_signed_in_user(tiny_project_signed_in):
    client, sid, out = tiny_project_signed_in
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200

    def last_activity():
        rows = asyncio.run(database.list_activity(limit=1))
        return (rows[0].action, rows[0].resource), rows[0]

    (action, resource), row = last_activity()
    assert (action, resource) == ("mask_edit", "c1/A1")
    assert row.username == ME
    assert json.loads(row.detail_json) == {"kind": "cell", "n_cells": 2}


def test_commit_without_signed_in_user_still_commits(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200
    assert asyncio.run(database.count_activity(action="mask_edit")) == 0


def test_commit_invalidates_render_cache(tiny_project):
    client, sid, out = tiny_project
    session = session_of(sid)
    cache_root = session.cache_root
    render = cache_root / "renders" / "c1" / "A1"
    render.mkdir(parents=True, exist_ok=True)
    (render / "masks.png").write_bytes(b"old render")
    other = cache_root / "renders" / "c1" / "A2"
    other.mkdir(parents=True, exist_ok=True)
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200
    assert not (cache_root / "renders" / "c1" / "A1").exists()
    assert other.exists(), "other images keep their renders"


def test_render_cache_is_cleared_before_the_replace_too(tiny_project, monkeypatch):
    """An engine that stops right after the replace (the editor then adopts its own file after a lost
    answer) must not leave a render of the old mask behind."""
    from cellquant.editor import state

    client, sid, out = tiny_project
    render = session_of(sid).cache_root / "renders" / "c1" / "A1"
    render.mkdir(parents=True, exist_ok=True)
    (render / "masks.png").write_bytes(b"old render")
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    seen = {}
    real = state.replace_retrying

    def spy(src, dst, timeout, before=None):
        if Path(dst) == mask_path(out):
            seen["render at replace"] = render.exists()
        return real(src, dst, timeout, before)

    monkeypatch.setattr(state, "replace_retrying", spy)
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200
    assert seen == {"render at replace": False}


# ── Windows: a handle open on the mask blocks os.replace ────────────────


def test_commit_waits_for_a_handle_that_blocks_the_replace(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp = write_tmp(mask, edited_mask())
    reader = open(mask, "rb")  # Python opens without FILE_SHARE_DELETE: os.replace fails meanwhile
    threading.Timer(0.3, reader.close).start()
    r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 200, r.text
    assert np.array_equal(np.load(mask), edited_mask())


def test_commit_gives_up_on_a_handle_held_too_long_and_leaves_the_mask_whole(tiny_project, monkeypatch):
    monkeypatch.setattr(commit_mod, "REPLACE_RETRY_SECONDS", 0.3)
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    tmp = write_tmp(mask, edited_mask())
    with open(mask, "rb"):
        r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    assert r.status_code == 503, r.text
    assert "in use" in r.json()["detail"]
    assert mask.read_bytes() == before and tmp.exists()
    assert np.array_equal(session_of(sid).masks.get("c1", {}).get("A1", make_mask()), make_mask())


# ── desktop only ────────────────────────────────────────────────────────


def test_editor_routes_are_404_without_the_launch_gate(tmp_path, monkeypatch, tiny_files):
    monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))
    monkeypatch.setenv("CELLQUANT_CACHE_DIR", str(tmp_path / "local cache"))
    monkeypatch.delenv("CELLQUANT_LAUNCH_TOKEN", raising=False)
    database._WAL_ENABLED.clear()
    with TestClient(create_app()) as client:
        r = client.post(f"{API}/experiments/scan", json={"path": str(tiny_files)})
        assert r.status_code == 200, r.text
        sid = r.json()["session_id"]
        mask = mask_path(tiny_files.parent / f"{tiny_files.name}_output")
        before = mask.read_bytes()
        tmp = write_tmp(mask, edited_mask())
        prepare = client.get(f"{API}/editor/{sid}/prepare", params={"condition": "c1", "base_name": "A1"})
        assert prepare.status_code == 404
        # Task 9's /flags and Task 8's /op sit behind the same desktop-only gate.
        flags = client.get(f"{API}/editor/{sid}/flags", params={"condition": "c1", "base_name": "A1"})
        assert flags.status_code == 404
        op = client.post(f"{API}/editor/{sid}/op", json={})
        assert op.status_code == 404
        r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fingerprint(mask), force=True)
        assert r.status_code == 404
        assert mask.read_bytes() == before
    get_session_manager().release_all_locks()


# ── editor/state.json ───────────────────────────────────────────────────


class _Session:
    def __init__(self, directory: Path, read_only=False):
        self.directory = directory
        self.read_only = read_only


def test_state_is_empty_without_a_file_and_read_only_never_writes(tmp_path):
    from cellquant.editor import state

    s = state.load_state(_Session(tmp_path))
    assert s.edited == {} and s.stale == {}
    state.mark_saved(_Session(tmp_path, read_only=True), "cell", "c1", "A1", "bob")
    assert not (tmp_path / "editor").exists()


def test_state_keeps_other_entries_and_survives_a_torn_file(tmp_path):
    from cellquant.editor import state

    session = _Session(tmp_path)
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    state.mark_saved(session, "cell", "c1", "A2", "eve")
    state.mark_saved(session, "nuclear", "c2", "A1", "bob")
    s = state.load_state(session)
    assert set(s.edited["cell"]["c1"]) == {"A1", "A2"} and s.edited["cell"]["c1"]["A2"]["by"] == "eve"
    assert set(s.stale["nuclear"]["c2"]) == {"A1"}

    # A corrupt file: a reader sees nothing (and touches nothing); a writer
    # moves it aside, keeping its bytes, before writing a new one.
    (tmp_path / "editor" / "state.json").write_text("{not json")
    assert state.load_state(session).edited == {}
    assert (tmp_path / "editor" / "state.json").read_text() == "{not json"
    state.mark_saved(session, "cell", "c1", "A3", "bob")
    aside = list((tmp_path / "editor").glob("state.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_text() == "{not json"
    assert set(state.load_state(session).edited["cell"]["c1"]) == {"A3"}


def test_state_that_is_not_utf8_is_moved_aside_like_corrupt_json(tmp_path):
    from cellquant.editor import state

    session = _Session(tmp_path)
    (tmp_path / "editor").mkdir()
    bad = b'{"edited": {"cell": ' + bytes([0xFF, 0xFE]) + b'}}'
    (tmp_path / "editor" / "state.json").write_bytes(bad)
    assert state.load_state(session).edited == {}, "a reader sees nothing"
    assert (tmp_path / "editor" / "state.json").read_bytes() == bad, "and touches nothing"
    state.mark_saved(session, "cell", "c1", "A1", "bob")  # a writer does not fail for ever
    aside = list((tmp_path / "editor").glob("state.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_bytes() == bad
    assert set(state.load_state(session).edited["cell"]["c1"]) == {"A1"}


def _hold_exclusively(path: Path):
    """Open ``path`` with no sharing at all (as some scanners and sync tools do); returns a closer."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    handle = k32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)  # GENERIC_READ, no share, OPEN_EXISTING
    assert handle not in (None, wintypes.HANDLE(-1).value), ctypes.get_last_error()
    return lambda: k32.CloseHandle(wintypes.HANDLE(handle))


def test_state_that_cannot_be_read_is_never_overwritten(tmp_path, monkeypatch):
    """A sharing violation is not an empty state: the write fails loudly and other entries survive."""
    from cellquant.editor import state

    monkeypatch.setattr(state, "SHARE_RETRY_SECONDS", 0.2)
    session = _Session(tmp_path)
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    path = tmp_path / "editor" / "state.json"
    before = path.read_bytes()
    release = _hold_exclusively(path)
    try:
        with pytest.raises(state.StateUnreadable):
            state.mark_saved(session, "cell", "c1", "A2", "eve")
    finally:
        release()
    assert path.read_bytes() == before
    state.mark_saved(session, "cell", "c1", "A2", "eve")
    assert set(state.load_state(session).edited["cell"]["c1"]) == {"A1", "A2"}


def test_commit_refuses_when_the_state_file_cannot_be_written(tiny_project, monkeypatch):
    """No mask is replaced without its edited/stale mark: an unreadable state.json fails the save (503)."""
    from cellquant.editor import state

    monkeypatch.setattr(state, "SHARE_RETRY_SECONDS", 0.2)
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    state.mark_saved(session_of(sid), "cell", "c2", "A1", "bob")  # an earlier edit of another image
    mask = mask_path(out)
    before = mask.read_bytes()
    tmp = write_tmp(mask, edited_mask())
    release = _hold_exclusively(out / "editor" / "state.json")
    try:
        r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    finally:
        release()
    assert r.status_code == 503, r.text
    assert mask.read_bytes() == before and tmp.exists()
    s = load_state(session_of(sid))
    assert "A1" in s.edited["cell"]["c2"] and "c1" not in s.edited["cell"]


def test_commit_marks_the_mask_before_replacing_it(tiny_project, monkeypatch):
    """If the engine stops right after the replace, the mask is already marked (pending), never edited but unmarked."""
    from cellquant.editor import state

    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    tmp = write_tmp(mask_path(out), edited_mask())
    seen = {}
    real = state.replace_retrying

    def spy(src, dst, timeout, before=None):
        if Path(dst) == mask_path(out):  # the mask's replace (state.json is replaced this way too)
            seen["state"] = load_state(session_of(sid))
        return real(src, dst, timeout, before)

    monkeypatch.setattr(state, "replace_retrying", spy)
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 200
    at_replace = seen["state"]
    assert at_replace.edited["cell"]["c1"]["A1"]["pending"] is True
    assert "A1" in at_replace.stale["cell"]["c1"]
    after = load_state(session_of(sid))
    assert "pending" not in after.edited["cell"]["c1"]["A1"] and after.edited["cell"]["c1"]["A1"]["by"] == ME


def test_a_failed_replace_takes_its_pending_mark_back(tiny_project, monkeypatch):
    from cellquant.editor import state

    monkeypatch.setattr(commit_mod, "REPLACE_RETRY_SECONDS", 0.2)
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    state.mark_saved(session_of(sid), "cell", "c1", "A1", "eve")  # edited earlier by eve
    earlier = load_state(session_of(sid)).edited["cell"]["c1"]["A1"]
    mask = mask_path(out)
    tmp = write_tmp(mask, edited_mask())
    with open(mask, "rb"):
        assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 503
    s = load_state(session_of(sid))
    assert s.edited["cell"]["c1"]["A1"] == earlier, "the earlier entry is back, not the pending one"


# ── I1: nothing written while the replace waits is overwritten ─────────


def test_commit_does_not_replace_a_mask_rewritten_while_the_replace_waits(tiny_project, monkeypatch):
    """A re-segmentation writing the mask in place (np.save, no commit lock) while the replace is
    blocked by an open handle must end in 409, with the rewrite kept.

    Deterministic: the rewrite happens at an exact point of the retry window (right after the
    first refused replace, before the next re-check), through the module's test seam, not by
    racing a thread against sleeps (that version failed under machine load)."""
    from cellquant.editor import state

    client, sid, out = tiny_project
    # Time never decides this test: the seam releases the handle on the first retry.
    monkeypatch.setattr(commit_mod, "REPLACE_RETRY_SECONDS", 60.0)
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    tmp = write_tmp(mask, edited_mask())
    resegmented = make_mask()
    resegmented[resegmented == 1] = 7
    reader = open(mask, "rb")  # blocks os.replace (no FILE_SHARE_DELETE)
    calls = []

    def resegment_in_the_window(dst, refused):
        calls.append(refused)
        if refused == 1 and Path(dst) == mask:
            rewrite_later(mask, resegmented)  # an in-place write: allowed alongside the reader
            reader.close()  # the next attempt could now replace: only the re-check stops it

    monkeypatch.setattr(state, "_after_refused_attempt", resegment_in_the_window)
    try:
        r = commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0)
    finally:
        reader.close()
    assert calls == [1], "the replace was refused once (the open handle), then the re-check stopped it"
    assert r.status_code == 409, r.text
    assert r.json()["current"] == fingerprint(mask)
    assert np.array_equal(np.load(mask), resegmented), "the re-segmentation is kept"


def test_commit_refuses_odd_names_and_truncated_files(tiny_project):
    client, sid, out = tiny_project
    fp0 = get_prepare(client, sid, "c1", "A1")["mask_fingerprint"]
    mask = mask_path(out)
    before = mask.read_bytes()
    tmp = write_tmp(mask, edited_mask())
    assert commit(client, sid, tmp_name=tmp.name + "\n", base_fingerprint=fp0).status_code == 400
    data = tmp.read_bytes()
    tmp.write_bytes(data[:-100])  # the right header, the data cut short
    assert commit(client, sid, tmp_name=tmp.name, base_fingerprint=fp0).status_code == 400
    assert mask.read_bytes() == before
