"""Stale results after mask edits, the partial update (CTCF), and what is
kept per image for it.

The video update and the re-segmentation guard are in
``test_stale_video.py`` and ``test_reseg_guard.py``.
"""
import json
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellquant.api.dependencies import get_task_queue
from cellquant.core.io.image_loader import load_image, normalize_image
from cellquant.editor import stale as stale_mod
from cellquant.editor import state
from cellquant.tasks import frames
from tests.editor.conftest import API, make_mask
from tests.editor.stale_helpers import (
    a2_mask, add_a2_masks, commit_edit, fingerprint, last_run, manifest, mask_file, run_quant,
    run_update, session_of, stale, wait_task,
)

REF = Path(__file__).parent / "fixtures" / "quant_reference.parquet"


def without(labels, cid):
    m = labels.copy()
    m[m == cid] = 0
    return m


@pytest.fixture
def quantified(tiny_project):
    """``tiny_project`` with five-cell A2 masks, quantified once (CPU, GFP)."""
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid)
    return client, sid, out


def exact(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_full_quantification_on_unedited_masks_unchanged(tiny_project):   # G7
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    df = run_quant(client, sid)
    if os.environ.get("CELLQUANT_WRITE_QUANT_REFERENCE") == "1":
        # Written once, with the worker as it was before Task 10.
        df.to_parquet(REF, index=False)
    exact(df, pd.read_parquet(REF))


def test_per_image_frame_parquet_round_trip_is_exact(tiny_project, monkeypatch):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    written = {}
    original = frames.FrameStore.write_frame

    def spy(self, name, df):
        written[name] = df.copy()
        return original(self, name, df)

    monkeypatch.setattr(frames.FrameStore, "write_frame", spy)
    run_quant(client, sid)
    assert len(written) == 4
    for name, df in written.items():
        exact(pd.read_parquet(out / "results" / "per_image" / name), df)
    m = manifest(out)
    assert m["images"]["c1"]["A1"]["mask_fp"] == fingerprint(mask_file(out, "c1", "A1"))
    assert m["images"]["c1"]["A1"]["rows"] == 3 and m["images"]["c1"]["A2"]["rows"] == 5


def test_partial_update_equals_full_run(quantified):
    client, sid, out = quantified
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    s = stale(client, sid)
    assert s["ctcf"] == [{"condition": "c1", "base_name": "A1", "kinds": ["cell"]}]
    assert s["ctcf_update"] == "partial"

    run_update(client, sid)
    after = session_of(sid).results_df.copy()
    rec = last_run(out)
    assert rec["partial"] is True and set(rec["images"]) == {"c1/A1"}
    assert sorted(rec["reused"]) == ["c1/A2", "c2/A1", "c2/A2"]
    assert rec["images"]["c1/A1"]["n_measured"] == 2
    assert stale(client, sid)["ctcf"] == []
    exact(pd.read_parquet(out / "results" / "ctcf_results.parquet"), after)
    a1 = after[(after.Condition == "c1") & (after.ImageSet == "A1")]
    assert a1.CellID.tolist() == [1, 3]

    full = run_quant(client, sid)            # the same masks, every image recomputed
    exact(after, full)                       # row order, dtypes and outlier flags included


def test_partial_update_recomputes_the_cross_image_outlier_flags(quantified):
    """c1's area outliers depend on every c1 image: deleting A1's 2000 px cell
    changes A2's flags, which an update must reflect although A2 was reused."""
    client, sid, out = quantified
    before = session_of(sid).results_df.copy()
    edited = make_mask()
    edited[60:100, 120:170] = 0
    edited[60:62, 120:122] = 2                  # cell 2 shrunk to 4 px
    commit_edit(client, sid, out, "c1", "A1", edited)
    run_update(client, sid)
    after = session_of(sid).results_df

    def flags(df):
        sel = (df.Condition == "c1") & (df.ImageSet == "A2")
        return df[sel]["is_outlier_area"].tolist()

    assert flags(after) != flags(before)
    exact(after, run_quant(client, sid))


def test_resegmented_image_is_never_reused(quantified, stub_cellpose):
    client, sid, out = quantified
    np.save(mask_file(out, "c1", "A2"), stub_cellpose.labels())   # outside the editor: no mark
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    s = stale(client, sid)
    assert s["ctcf"] == [{"condition": "c1", "base_name": "A1", "kinds": ["cell"]},
                         {"condition": "c1", "base_name": "A2", "kinds": ["cell"]}]
    run_update(client, sid)
    after = session_of(sid).results_df.copy()
    assert manifest(out)["images"]["c1"]["A2"]["mask_fp"] == fingerprint(mask_file(out, "c1", "A2"))
    assert set(last_run(out)["images"]) == {"c1/A1", "c1/A2"}
    exact(after, run_quant(client, sid))


def test_empty_image_frames_are_skipped_on_combine(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    np.save(mask_file(out, "c1", "A2"), np.zeros((200, 300), np.int32))
    run_quant(client, sid)
    m = manifest(out)
    assert m["images"]["c1"]["A2"]["rows"] == 0 and m["images"]["c1"]["A2"]["file"] is None
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    run_update(client, sid)
    partial = session_of(sid).results_df.copy()
    assert "c1/A2" in last_run(out)["reused"]
    exact(partial, run_quant(client, sid))


def test_update_clears_only_entries_saved_before_task_start(quantified, monkeypatch):
    client, sid, out = quantified
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    session = session_of(sid)
    original = frames.FrameStore.write_frame

    def edit_lands_meanwhile(self, name, df):
        # A save of the same image committed while the update runs.
        state.mark_saved(session, "cell", "c1", "A1", "bob")
        return original(self, name, df)

    monkeypatch.setattr(frames.FrameStore, "write_frame", edit_lands_meanwhile)
    run_update(client, sid)
    stale_after = [(s["condition"], s["base_name"]) for s in stale(client, sid)["ctcf"]]
    assert ("c1", "A1") in stale_after


def test_update_clears_the_marks_of_the_images_it_recomputed_only(quantified):
    client, sid, out = quantified
    session = session_of(sid)
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    # A mark for an image that has no mask: the update cannot recompute it.
    session.conditions["c2"]["image_sets"]["A3"] = dict(session.conditions["c2"]["image_sets"]["A1"])
    state.mark_saved(session, "cell", "c2", "A3", "bob")
    run_update(client, sid)
    left = [(s["condition"], s["base_name"]) for s in stale(client, sid)["ctcf"]]
    assert left == [("c2", "A3")]


def test_update_without_params_is_409_with_guidance(tiny_project):
    client, sid, out = tiny_project
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    assert stale(client, sid)["ctcf_update"] == "unavailable"
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 409 and "Quantification page" in r.json()["detail"]
    assert not (out / "results" / "ctcf_results.parquet").exists()


def test_a_run_from_before_the_record_kept_settings_is_never_guessed(quantified):
    client, sid, out = quantified
    record = out / "results" / "analysis_runs.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["runs"].append({"kind": "quantification", "at": "2026-11-30T10:00:00+00:00",
                         "images": {"c1/A1": {"quantified": True, "n_measured": 3}}})
    record.write_text(json.dumps(data), encoding="utf-8")
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    assert stale(client, sid)["ctcf_update"] == "unavailable"
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 409 and "Quantification page" in r.json()["detail"]


def test_results_from_a_run_the_record_lost_are_never_replaced_with_older_settings(quantified):
    """The run record is best effort. If the latest run's entry was lost, the results (and the
    frame manifest) belong to a run the record does not know; an update must not silently
    recompute everything with the previous run's settings."""
    client, sid, out = quantified
    mpath = out / "results" / "per_image" / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["params_sha"] = "0" * 64  # written by a run whose record entry was lost
    mpath.write_text(json.dumps(m), encoding="utf-8")
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    assert stale(client, sid)["ctcf_update"] == "unavailable"
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 409 and "Quantification page" in r.json()["detail"]


def test_nothing_stale_is_409(quantified):
    client, sid, _ = quantified
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 409 and r.json()["detail"] == "Nothing to update"


def test_project_without_manifest_gets_full_update(quantified):
    client, sid, out = quantified
    (out / "results" / "per_image" / "manifest.json").unlink()
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    assert stale(client, sid)["ctcf_update"] == "full"
    run_update(client, sid)
    after = session_of(sid).results_df.copy()
    rec = last_run(out)
    assert rec["partial"] is False and set(rec["images"]) == {"c1/A1", "c1/A2", "c2/A1", "c2/A2"}
    exact(after, run_quant(client, sid))


def test_a_tampered_frame_is_recomputed_not_reused(quantified):
    client, sid, out = quantified
    entry = manifest(out)["images"]["c2"]["A2"]
    frame = out / "results" / "per_image" / entry["file"]
    df = pd.read_parquet(frame)
    df.loc[0, "GFP_CTCF"] = 1.0
    df.to_parquet(frame, index=False)                 # same name, other content
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    run_update(client, sid)
    assert "c2/A2" in last_run(out)["images"]
    exact(session_of(sid).results_df.copy(), run_quant(client, sid))


def test_cancelled_update_writes_nothing(quantified, monkeypatch):
    client, sid, out = quantified
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    results = out / "results" / "ctcf_results.parquet"
    before = results.read_bytes(), (out / "results" / "per_image" / "manifest.json").read_bytes()
    original = frames.FrameStore.write_frame

    def cancel(self, name, df):
        for task in list(get_task_queue()._tasks.values()):
            if task.task_type == "quantification" and task.status == "running":
                task.status = "cancelled"
        return original(self, name, df)

    monkeypatch.setattr(frames.FrameStore, "write_frame", cancel)
    r = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert r.status_code == 200, r.text
    task = wait_task(r.json()["task_id"])
    assert task.status == "cancelled" and task.result.get("cancelled") is True
    assert (results.read_bytes(), (out / "results" / "per_image" / "manifest.json").read_bytes()) == before
    assert [(s["condition"], s["base_name"]) for s in stale(client, sid)["ctcf"]] == [("c1", "A1")]


def test_results_file_is_replaced_in_one_step(quantified, monkeypatch):
    """Readers see the old table or the new one: the table is never written in place."""
    client, sid, out = quantified
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    results = out / "results" / "ctcf_results.parquet"
    replaced = []
    real_replace = os.replace

    def spy(src, dst):
        if Path(dst) == results:
            replaced.append(Path(src).name)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", _refuse_path_writes(pd.DataFrame.to_parquet, results))
    run_update(client, sid)
    assert len(replaced) == 1 and replaced[0].startswith(".ctcf_results.parquet.tmp-")


def _refuse_path_writes(real, target):
    def to_parquet(self, path=None, *args, **kwargs):
        if path is not None and not hasattr(path, "write") and Path(path) == target:
            raise AssertionError("the results table was written in place")
        return real(self, path, *args, **kwargs)
    return to_parquet


def test_stale_endpoint_on_read_only_session_reads_holder_state(tiny_project_read_only):
    import types

    client, sid, out = tiny_project_read_only
    holder_session = types.SimpleNamespace(directory=out, read_only=False)
    state.mark_saved(holder_session, "cell", "c1", "A1", "alice")
    r = stale(client, sid)
    assert r["ctcf"] == [{"condition": "c1", "base_name": "A1", "kinds": ["cell"]}]
    assert r["ctcf_update"] == "unavailable"
    up = client.post(f"{API}/quantification/update", json={"session_id": sid})
    assert up.status_code == 423


def test_stale_endpoint_is_503_when_the_state_cannot_be_read(quantified):
    client, sid, out = quantified
    (out / "editor").mkdir(exist_ok=True)
    (out / "editor" / "state.json").write_text("{not json", encoding="utf-8")
    r = client.get(f"{API}/editor/{sid}/stale")
    assert r.status_code == 503 and "cannot be read" in r.json()["detail"]
    assert client.post(f"{API}/quantification/update", json={"session_id": sid}).status_code == 503


# ── edited nuclear masks (mitochondrial correction) ──────────────


def nuclei() -> np.ndarray:
    m = np.zeros((200, 300), np.int32)
    m[20:30, 20:30] = 1
    m[75:85, 140:150] = 2
    m[165:175, 230:240] = 3
    return m


def dapi_input(out: Path, cond: str, base: str) -> np.ndarray:
    folder = out.parent / out.name[: -len("_output")]
    return normalize_image(load_image(folder / cond / f"{base}_DAPI.tif"))


def nuclei_calls(stub, out):
    """The (condition, base) whose DAPI image the nuclei model was given."""
    found = []
    for model, img in stub.calls:
        if model != "nuclei":
            continue
        for cond in ("c1", "c2"):
            for base in ("A1", "A2"):
                if np.array_equal(img, dapi_input(out, cond, base)):
                    found.append((cond, base))
    return found


def test_edited_nuclear_mask_used_only_when_edited(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    mito = {"mitochondrial_markers": ["GFP"]}
    before = run_quant(client, sid, **mito)
    assert nuclei_calls(stub_cellpose, out) == [("c1", "A1"), ("c1", "A2"), ("c2", "A1"), ("c2", "A2")]

    commit_edit(client, sid, out, "c1", "A1", nuclei(), kind="nuclear")
    assert stale(client, sid)["ctcf"] == [{"condition": "c1", "base_name": "A1", "kinds": ["nuclear"]}]
    stub_cellpose.calls.clear()
    after = run_quant(client, sid, **mito)
    assert nuclei_calls(stub_cellpose, out) == [("c1", "A2"), ("c2", "A1"), ("c2", "A2")]
    assert manifest(out)["images"]["c1"]["A1"]["nuclear_fp"] == \
        fingerprint(mask_file(out, "c1", "A1", "_nuclear_masks.npy"))
    assert manifest(out)["images"]["c1"]["A2"]["nuclear_fp"] is None

    def rows(df, cond, base, drop_flags=False):
        r = df[(df.Condition == cond) & (df.ImageSet == base)].reset_index(drop=True)
        return r.drop(columns=[c for c in r.columns if c.startswith("is_outlier_")]) if drop_flags else r

    for base in ("A1", "A2"):                       # another condition: untouched, flags too
        exact(rows(after, "c2", base), rows(before, "c2", base))
    exact(rows(after, "c1", "A2", True), rows(before, "c1", "A2", True))
    assert not rows(after, "c1", "A1").equals(rows(before, "c1", "A1"))


def test_update_after_a_nuclear_edit_equals_full_run(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    mito = {"mitochondrial_markers": ["GFP"]}
    run_quant(client, sid, **mito)
    commit_edit(client, sid, out, "c1", "A1", nuclei(), kind="nuclear")
    stub_cellpose.calls.clear()
    run_update(client, sid)
    assert nuclei_calls(stub_cellpose, out) == []          # only c1/A1, from its edited file
    after = session_of(sid).results_df.copy()
    exact(after, run_quant(client, sid, **mito))


# ── the staleness function the cell list's flags use ─────────────


def test_image_status_contract(quantified):
    client, sid, out = quantified
    session = session_of(sid)
    fresh = stale_mod.image_status(session, "c1", "A1")
    assert fresh == {"quantified": True, "n_measured": 3, "stale": False, "reason": None}

    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    assert stale_mod.image_status(session, "c1", "A1") == \
        {"quantified": True, "n_measured": 3, "stale": True, "reason": "edited"}

    state.begin_save(session, "cell", "c2", "A1", "bob")
    assert stale_mod.image_status(session, "c2", "A1")["reason"] == "edit_pending"

    np.save(mask_file(out, "c2", "A2"), np.flipud(a2_mask()))
    assert stale_mod.image_status(session, "c2", "A2")["reason"] == "mask_changed"

    (out / "editor" / "state.json").write_bytes(b"\x00garbage")
    assert stale_mod.image_status(session, "c1", "A2") == \
        {"quantified": True, "n_measured": 5, "stale": True, "reason": "state_unreadable"}


def test_image_status_not_quantified_and_legacy_results(tiny_project):
    client, sid, out = tiny_project
    session = session_of(sid)
    assert stale_mod.image_status(session, "c1", "A1") == \
        {"quantified": False, "n_measured": 0, "stale": False, "reason": None}
    # Results from before the run record: the table's rows count.
    session.results_df = pd.DataFrame({"Condition": ["c1", "c1"], "ImageSet": ["A1", "A1"], "CellID": [1, 2]})
    assert stale_mod.image_status(session, "c1", "A1") == \
        {"quantified": True, "n_measured": 2, "stale": False, "reason": None}


def test_image_status_resegmented_by_the_record_when_no_manifest(quantified):
    client, sid, out = quantified
    session = session_of(sid)
    (out / "results" / "per_image" / "manifest.json").unlink()
    record = out / "results" / "analysis_runs.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["runs"].append({"kind": "segmentation", "images": {"c2/A1": {"model": "Cellpose-SAM"},
                                                           "c2/A2": {"model": "existing mask — model not recorded by this run"}}})
    record.write_text(json.dumps(data), encoding="utf-8")
    assert stale_mod.image_status(session, "c2", "A1")["reason"] == "resegmented"
    assert stale_mod.image_status(session, "c2", "A2")["stale"] is False
    assert {"condition": "c2", "base_name": "A1", "kinds": ["cell"]} in stale(client, sid)["ctcf"]


# ── state.py: clear_stale / edited_items / clear_edited ──────────


def test_clear_stale_keeps_later_entries_and_edited(tiny_project):
    from datetime import datetime, timezone

    _, sid, _ = tiny_project
    session = session_of(sid)
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    state.mark_saved(session, "nuclear", "c1", "A2", "bob")
    cut = datetime.now(timezone.utc)
    state.mark_saved(session, "cell", "c2", "A1", "bob")
    state.clear_stale(session, {"cell", "nuclear"}, None, before=cut)
    st = state.load_state(session)
    assert set(st.stale["cell"]["c1"]) == set() and set(st.stale["cell"]["c2"]) == {"A1"}
    assert st.stale["nuclear"] == {"c1": {}}
    assert state.edited_items(session, {"cell", "nuclear"}) == [("c1", "A1"), ("c1", "A2"), ("c2", "A1")]


def test_clear_stale_with_items_clears_only_those(tiny_project):
    from datetime import datetime, timedelta, timezone

    _, sid, _ = tiny_project
    session = session_of(sid)
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    state.mark_saved(session, "cell", "c1", "A2", "bob")
    state.clear_stale(session, {"cell"}, [("c1", "A2")], before=datetime.now(timezone.utc) + timedelta(seconds=1))
    assert set(state.load_state(session).stale["cell"]["c1"]) == {"A1"}


def test_clear_and_edited_items_refuse_a_corrupt_state(tiny_project):
    from datetime import datetime, timezone

    _, sid, out = tiny_project
    session = session_of(sid)
    path = out / "editor" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    for bad in (b"{not json", b"[]", b'{"version": 2, "edited": {}}', b'{"version": 1, "edited": []}'):
        path.write_bytes(bad)
        with pytest.raises(state.StateUnreadable):
            state.edited_items(session, {"cell"})
        with pytest.raises(state.StateUnreadable):
            state.clear_stale(session, {"cell"}, None, before=datetime.now(timezone.utc))
        with pytest.raises(state.StateUnreadable):
            state.clear_edited(session, {"cell"}, [("c1", "A1")])
        assert path.read_bytes() == bad                    # never "repaired" into "nothing edited"


def test_edited_items_counts_an_odd_section_as_every_image(tiny_project):
    _, sid, out = tiny_project
    session = session_of(sid)
    path = out / "editor" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "edited": {"cell": {"c2": "??"}}, "stale": {}}), encoding="utf-8")
    assert state.edited_items(session, {"cell"}) == [("c2", "A1"), ("c2", "A2")]
    path.write_text(json.dumps({"version": 1, "edited": {"nuclear": 7}, "stale": {}}), encoding="utf-8")
    assert len(state.edited_items(session, {"nuclear"})) == 4


def test_clear_edited_removes_every_logins_journal_of_that_mask_only(tiny_project, tmp_path):
    import subprocess

    from tests.editor.stale_helpers import journal, write_journal

    client, sid, out = tiny_project
    session = session_of(sid)
    state.mark_saved(session, "cell", "c1", "A1", "bob")
    mine = write_journal(out, "c1", "A1", "%42ob")
    theirs = write_journal(out, "c1", "A1", "%53aini%20%4Cab")
    nuclear = write_journal(out, "c1", "A1", "%42ob", "_nuclear_masks.npy")
    other_mask = write_journal(out, "c1", "A2", "%42ob")
    lookalike = mine.parent / "A1_masks.npy.x.npy.%42ob.cqj"     # a journal of another file
    lookalike.write_bytes(b"x")
    orphaned = mine.parent / f"{mine.name}.orphaned-20261201-101010"
    orphaned.write_bytes(b"x")
    victim = tmp_path / "victim folder"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")
    junction = journal(out, "c1", "A1", "junction")
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(victim)], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout + made.stderr

    state.clear_edited(session, {"cell"}, [("c1", "A1")])
    assert not mine.exists() and not theirs.exists() and not junction.exists()
    assert (victim / "keep.txt").read_text() == "keep"
    assert nuclear.exists() and other_mask.exists() and lookalike.exists() and orphaned.exists()
    assert state.edited_items(session, {"cell"}) == []
    assert "A1" in state.load_state(session).stale["cell"]["c1"]      # stale is left alone


def test_a_linked_journal_folder_counts_as_edited_and_is_never_followed(tiny_project, tmp_path):
    import subprocess

    _, sid, out = tiny_project
    session = session_of(sid)
    victim = tmp_path / "elsewhere"
    victim.mkdir()
    (victim / "A1_masks.npy.%42ob.cqj").write_bytes(b"not ours")
    edits = mask_file(out, "c1", "A1").parent / ".edits"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(edits), str(victim)], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout + made.stderr
    assert stale_mod.is_edited(session, ["cell"], "c1", "A1")
    stale_mod.remove_journals(mask_file(out, "c1", "A1"))
    assert (victim / "A1_masks.npy.%42ob.cqj").read_bytes() == b"not ours"
