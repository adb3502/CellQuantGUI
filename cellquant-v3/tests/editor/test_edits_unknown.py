"""A corrupt ``state.json`` set aside: which masks were edited is unknown.

Task 5's writers move a corrupt state file aside (``state.json.corrupt-*``)
and start afresh so saves keep working; the edited marks it held are gone.
Until an administrator or the project's owner says the masks were checked,
the re-segmentation guard and staleness treat every image that has a mask as
edited / out of date.
"""
import json

import numpy as np
import pytest

from cellquant.auth import database
from cellquant.editor import stale as stale_mod
from cellquant.editor import state
from tests.editor.conftest import API, make_mask
from tests.editor.stale_helpers import (
    a2_mask, add_a2_masks, commit_edit, mask_file, run_quant, session_of, stale, wait_task,
)

SEG = {"model_type": "cpsam", "use_gpu": False, "diameter": 30.0, "segmentation_suffixes": ["GFP"]}
TORN = b'{"version": 1, "edited": {"cell": {"c1": {"A1"'


@pytest.fixture(autouse=True)
def _never_a_real_model(stub_cellpose):
    """Any segmentation these tests start (even one a regression lets through) runs the CPU stub."""


def run_seg(client, sid, **over):
    return client.post(f"{API}/segmentation/run", json={"session_id": sid, **SEG, **over})


def state_file(out):
    return out / "editor" / "state.json"


def corrupt_then_save(client, sid, out, cond="c2", base="A2"):
    """A torn state file, then an editor save: Task 5's writer sets it aside and starts afresh."""
    path = state_file(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(TORN)
    labels = make_mask()
    commit_edit(client, sid, out, cond, base, labels)
    return path


def edited_of(r):
    return [(e["condition"], e["base_name"]) for e in r.json()["edited"]]


def test_a_save_after_a_corrupt_state_leaves_a_dated_marker(tiny_project):
    client, sid, out = tiny_project
    path = corrupt_then_save(client, sid, out)
    aside = sorted(p.name for p in path.parent.glob("state.json.corrupt-*"))
    assert len(aside) == 1 and (path.parent / aside[0]).read_bytes() == TORN   # kept, byte for byte
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["recovered_from_corrupt"]["set_aside"] == aside[0]
    assert data["recovered_from_corrupt"]["at"]
    # Every later write keeps it.
    commit_edit(client, sid, out, "c1", "A1", make_mask())
    assert json.loads(path.read_text(encoding="utf-8"))["recovered_from_corrupt"] == data["recovered_from_corrupt"]
    info = state.edits_unknown(session_of(sid))
    assert info == {"since": data["recovered_from_corrupt"]["at"], "set_aside": aside}


def test_after_recovery_every_image_with_a_mask_counts_as_edited(tiny_project):
    client, sid, out = tiny_project
    corrupt_then_save(client, sid, out)            # marks c2/A2 (the only mark the fresh file knows)
    r = run_seg(client, sid)
    assert r.status_code == 409
    # c1/A1 and c2/A1 have masks the lost state may have marked; c1/A2 has none: not listed.
    assert edited_of(r) == [("c1", "A1"), ("c2", "A1"), ("c2", "A2")]
    assert r.json()["edited_count"] == 3
    assert r.json()["edits_unknown"]["set_aside"]


def test_a_set_aside_file_alone_is_enough(tiny_project):
    """A recovery from before the marker existed leaves only the set-aside file."""
    client, sid, out = tiny_project
    path = state_file(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "edited": {}, "stale": {}}), encoding="utf-8")
    (path.parent / "state.json.corrupt-20261201-101010-ab12").write_bytes(TORN)
    r = run_seg(client, sid)
    assert r.status_code == 409 and edited_of(r) == [("c1", "A1"), ("c2", "A1")]
    assert r.json()["edits_unknown"] == {"since": None, "set_aside": ["state.json.corrupt-20261201-101010-ab12"]}


def test_skip_keeps_every_existing_mask_and_segments_the_rest(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    corrupt_then_save(client, sid, out)
    before = {(c, b): mask_file(out, c, b).read_bytes() for c, b in (("c1", "A1"), ("c2", "A1"), ("c2", "A2"))}
    r = run_seg(client, sid, edited="skip")
    assert r.status_code == 200, r.text
    assert wait_task(r.json()["task_id"]).status == "complete"
    assert {k: mask_file(out, *k).read_bytes() for k in before} == before
    assert np.array_equal(np.load(mask_file(out, "c1", "A2")), stub_cellpose.labels())


def test_overwrite_replaces_exactly_the_listed_masks_and_the_flag_stays(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    corrupt_then_save(client, sid, out)
    r = run_seg(client, sid, edited="overwrite")
    assert r.status_code == 200, r.text
    assert wait_task(r.json()["task_id"]).status == "complete"
    for c, b in (("c1", "A1"), ("c2", "A1"), ("c2", "A2"), ("c1", "A2")):
        assert np.array_equal(np.load(mask_file(out, c, b)), stub_cellpose.labels())
    # Only a person who checked the masks clears it.
    assert state.edits_unknown(session_of(sid)) is not None


def test_staleness_reports_every_quantified_image_with_a_mask(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid)
    session = session_of(sid)
    assert stale(client, sid)["ctcf"] == [] and stale(client, sid)["edits_unknown"] is None
    path = state_file(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(TORN)
    state.mark_saved(session, "video", "c1", "A1", "bob")      # any save repairs: the marker is written
    assert json.loads(path.read_text(encoding="utf-8"))["recovered_from_corrupt"]
    for c in ("c1", "c2"):
        for b in ("A1", "A2"):
            assert stale_mod.image_status(session, c, b) == \
                {"quantified": True, "n_measured": 5 if b == "A2" else 3, "stale": True, "reason": "state_recovered"}
            assert stale_mod.flags_status(session, c, b)["reason"] == "state_recovered"
    s = stale(client, sid)
    assert [(i["condition"], i["base_name"], i["kinds"]) for i in s["ctcf"]] == [
        ("c1", "A1", ["cell"]), ("c1", "A2", ["cell"]), ("c2", "A1", ["cell"]), ("c2", "A2", ["cell"])]
    assert s["edits_unknown"]["set_aside"]


def test_an_image_without_a_mask_is_not_listed_as_stale_video(tiny_video_project):
    client, sid, out = tiny_video_project
    (out / "editor").mkdir(parents=True, exist_ok=True)
    (out / "editor" / "state.json.corrupt-x").write_bytes(TORN)
    assert stale(client, sid)["video"] == [{"condition": "c1", "base_name": "V1"}]


# ── "I have checked": clearing the flag ──────────────────────────


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def admin_token(tiny_project):
    client, sid, out = tiny_project
    r = client.post(f"{API}/auth/setup",
                    json={"username": "bob", "email": "bob@example.com", "password": "correct-horse"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def user_token(client, admin, name):
    r = client.post(f"{API}/auth/register", headers=bearer(admin),
                    json={"username": name, "email": f"{name}@example.com", "password": "pw-" + name})
    assert r.status_code == 201, r.text
    r = client.post(f"{API}/auth/login", json={"username": name, "password": "pw-" + name})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def clear(client, sid, token):
    return client.post(f"{API}/editor/{sid}/edits-unknown/clear", headers=bearer(token))


def activity(action):
    import asyncio
    return [a for a in asyncio.run(database.list_activity(limit=1000)) if a.action == action]


def test_an_admin_clears_the_flag_and_the_files_are_kept(tiny_project, admin_token):
    client, sid, out = tiny_project
    path = corrupt_then_save(client, sid, out)
    (path.parent / "state.json.corrupt-20261201-101010-ab12").write_bytes(b"older")
    r = clear(client, sid, admin_token)
    assert r.status_code == 200, r.text
    renamed = r.json()["renamed"]
    assert len(renamed) == 2 and all(n.startswith("state.json.resolved-") for n in renamed)
    assert not list(path.parent.glob("state.json.corrupt-*"))
    assert (path.parent / "state.json.resolved-20261201-101010-ab12").read_bytes() == b"older"
    assert "recovered_from_corrupt" not in json.loads(path.read_text(encoding="utf-8"))
    assert state.edits_unknown(session_of(sid)) is None
    # Back to the marks: only c2/A2, saved after the recovery, is edited.
    r = run_seg(client, sid)
    assert r.status_code == 409 and edited_of(r) == [("c2", "A2")]
    assert "edits_unknown" not in r.json()
    logged = activity("edits_unknown_cleared")
    assert len(logged) == 1 and logged[0].username == "bob" and sorted(json.loads(logged[0].detail_json)["renamed"]) == sorted(renamed)


def test_only_an_admin_or_the_projects_owner_may_clear(tiny_project, admin_token, tiny_files):
    client, sid, out = tiny_project
    corrupt_then_save(client, sid, out)
    carol = user_token(client, admin_token, "carol")
    r = clear(client, sid, carol)
    assert r.status_code == 403 and "owner" in r.json()["detail"]
    assert state.edits_unknown(session_of(sid)) is not None
    assert client.post(f"{API}/editor/{sid}/edits-unknown/clear").status_code == 401
    # carol's project is this experiment: she may.
    r = client.post(f"{API}/projects", headers=bearer(carol),
                    json={"name": "plate 1", "folder_path": str(tiny_files)})
    assert r.status_code in (200, 201), r.text
    assert clear(client, sid, carol).status_code == 200
    assert state.edits_unknown(session_of(sid)) is None


def test_a_read_only_window_cannot_clear(tiny_project_read_only):
    client, sid, out = tiny_project_read_only
    r = client.post(f"{API}/auth/setup",
                    json={"username": "bob", "email": "bob@example.com", "password": "correct-horse"})
    (out / "editor").mkdir(parents=True, exist_ok=True)
    (out / "editor" / "state.json.corrupt-x").write_bytes(TORN)
    assert clear(client, sid, r.json()["access_token"]).status_code == 423
    assert (out / "editor" / "state.json.corrupt-x").exists()


def test_clearing_refuses_an_unreadable_state(tiny_project, admin_token):
    client, sid, out = tiny_project
    path = state_file(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "state.json.corrupt-x").write_bytes(TORN)
    path.write_bytes(TORN)                                     # corrupt again, not yet set aside
    assert clear(client, sid, admin_token).status_code == 503
    assert (path.parent / "state.json.corrupt-x").exists()
