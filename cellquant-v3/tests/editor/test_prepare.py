import subprocess
import sys
from pathlib import Path

import numpy as np

from cellquant import paths
from cellquant.api.dependencies import get_session_manager
from cellquant.editor import pyramid
from tests.editor.conftest import (
    SHAPE, get_prepare, make_mask, prepare_raw, snapshot,
)

ROOT = Path(__file__).resolve().parents[2]


def session_of(sid):
    return get_session_manager().find_session(sid)


def test_prepare_cell_kind(tiny_project):
    client, sid, out = tiny_project
    r = get_prepare(client, sid, "c1", "A1", "cell")
    assert r["editable"] and r["view_only_reason"] is None
    assert (r["width"], r["height"], r["kind"]) == (300, 200, "cell")
    assert [c["name"] for c in r["channels"]] == ["DAPI", "GFP"]
    ch = r["channels"][0]
    assert ch["dtype"] == "u16" and ch["levels"] == 1
    assert Path(ch["pyramid_dir"], "meta.json").exists() and ch["display_max"] > ch["display_min"]
    assert ch["plane_min"] <= ch["display_min"] < ch["display_max"] <= ch["plane_max"]
    assert Path(ch["pyramid_dir"]).is_relative_to(paths.pyramid_cache_dir())
    assert r["journal_path"].endswith(".edits\\A1_masks.npy.cqj")
    assert Path(r["journal_path"]).parent == out / "masks" / "c1" / ".edits"
    assert r["roiset_path"].endswith("A1_RoiSet.zip")
    assert Path(r["roiset_path"]).parent == out / "masks" / "c1"
    assert r["login"] == "bob"
    assert r["staged_dir"] == str(paths.staged_dir())
    assert r["fiji_image_path"] == r["channels"][0]["source_path"]
    assert r["mask_exists"] and r["mask_path"] == str(out / "masks" / "c1" / "A1_masks.npy")
    st = Path(r["mask_path"]).stat()
    assert r["mask_fingerprint"] == {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def test_prepare_nuclear_names(tiny_project):
    client, sid, out = tiny_project
    r = get_prepare(client, sid, "c1", "A1", "nuclear")
    assert r["kind"] == "nuclear" and not r["mask_exists"]
    assert r["mask_path"].endswith("A1_nuclear_masks.npy")
    assert r["roiset_path"].endswith("A1_nuclear_RoiSet.zip")
    assert r["journal_path"].endswith(".edits\\A1_nuclear_masks.npy.cqj")
    assert len(r["channels"]) == 2


def test_prepare_read_only_is_view_only_and_writes_nothing_in_output(tiny_project_read_only):
    client, sid, out = tiny_project_read_only
    assert session_of(sid).read_only and session_of(sid).locked_by == "alice"
    before = snapshot(out)
    r = get_prepare(client, sid, "c1", "A1")
    assert not r["editable"]
    assert r["view_only_reason"] == "this project is open in another CellQuant window (alice)"
    assert r["journal_path"] is None and r["roiset_path"] is None
    assert Path(r["channels"][0]["pyramid_dir"]).is_relative_to(paths.pyramid_cache_dir())
    pyramid.wait_idle()
    assert snapshot(out) == before


def test_prepare_unwritable_folder_reason(tiny_project):
    client, sid, _ = tiny_project
    s = session_of(sid)
    s.read_only, s.locked_by = True, None
    r = get_prepare(client, sid, "c1", "A1")
    assert r["view_only_reason"] == "the output folder cannot be written" and not r["editable"]


def test_reason_never_contains_none(tiny_project):
    client, sid, _ = tiny_project
    s = session_of(sid)
    s.tracked_masks = {"c1": {"A1": make_mask()}}
    reasons = []
    for read_only, locked_by, kind in [(True, "alice", "cell"), (True, None, "cell"),
                                       (True, "", "cell"), (False, None, "tracked")]:
        s.read_only, s.locked_by = read_only, locked_by
        reasons.append(get_prepare(client, sid, "c1", "A1", kind)["view_only_reason"])
    assert all(r and "None" not in r for r in reasons), reasons
    assert reasons[3] == "tracked time-lapse masks cannot be edited"


def test_available_kinds_rule(tiny_project):
    client, sid, out = tiny_project
    assert get_prepare(client, sid, "c1", "A1")["available_kinds"] == ["cell", "nuclear"]
    assert get_prepare(client, sid, "c2", "A1")["available_kinds"] == ["cell"]
    # a saved nuclear mask makes the kind available even without a suffix
    np.save(out / "masks" / "c2" / "A1_nuclear_masks.npy", make_mask())
    assert get_prepare(client, sid, "c2", "A1")["available_kinds"] == ["cell", "nuclear"]
    # a video projection and a tracked mask add their kinds, in order
    proj = out / "projections" / "c2"
    assert not proj.exists()  # asking for kinds creates no folders
    proj.mkdir(parents=True)
    np.save(proj / "A1_projection.npy", np.ones(SHAPE, np.float32))
    session_of(sid).tracked_masks = {"c2": {"A1": make_mask()}}
    assert get_prepare(client, sid, "c2", "A1")["available_kinds"] == [
        "cell", "nuclear", "video", "tracked"]


def test_prepare_without_mask_reports_missing(tiny_project):
    client, sid, _ = tiny_project
    r = get_prepare(client, sid, "c1", "A2")
    assert r["mask_exists"] is False and r["mask_fingerprint"] is None
    assert r["editable"] and r["journal_path"].endswith("A2_masks.npy.cqj")


def test_prepare_video_kind(tiny_project):
    client, sid, out = tiny_project
    proj = out / "projections" / "c1"
    proj.mkdir(parents=True)
    img = (np.arange(SHAPE[0] * SHAPE[1], dtype=np.float32).reshape(SHAPE)) / 7
    np.save(proj / "A1_projection.npy", img)
    r = get_prepare(client, sid, "c1", "A1", "video")
    assert [c["name"] for c in r["channels"]] == ["projection"]
    assert r["channels"][0]["dtype"] == "f32"
    assert r["channels"][0]["source_path"].endswith("A1_projection.npy")
    # The video flow reads the image set's first file as its time-lapse source
    # (api/routers/video.py:_video_path), so the two are the same file by construction.
    from cellquant.api.routers.video import _video_path
    assert r["fiji_image_path"] == _video_path(session_of(sid), "c1", "A1")
    assert r["fiji_image_path"].endswith("A1_DAPI.tif")
    assert r["mask_path"].endswith("A1_video_masks.npy") and not r["mask_exists"]
    assert r["roiset_path"].endswith("A1_video_RoiSet.zip") and r["editable"]


def test_prepare_tracked_is_view_only_and_keyed_by_content(tiny_project):
    client, sid, _ = tiny_project
    t1 = make_mask()
    t2 = make_mask()
    t2[0:5, 0:5] = 9
    session_of(sid).tracked_masks = {"c1": {"A1": t1}}
    r1 = get_prepare(client, sid, "c1", "A1", "tracked")
    assert not r1["editable"] and r1["view_only_reason"] == "tracked time-lapse masks cannot be edited"
    assert r1["journal_path"] is None
    assert Path(r1["mask_path"]).is_relative_to(paths.cache_dir())
    assert np.array_equal(np.load(r1["mask_path"]), t1) and r1["mask_fingerprint"]
    session_of(sid).tracked_masks = {"c1": {"A1": t2}}
    r2 = get_prepare(client, sid, "c1", "A1", "tracked")
    assert r2["mask_path"] != r1["mask_path"] and np.array_equal(np.load(r2["mask_path"]), t2)
    # same content again: same file
    session_of(sid).tracked_masks = {"c1": {"A1": t1.copy()}}
    assert get_prepare(client, sid, "c1", "A1", "tracked")["mask_path"] == r1["mask_path"]


def test_prepare_unavailable_kind_is_404(tiny_project):
    client, sid, _ = tiny_project
    r = prepare_raw(client, sid, "c1", "A1", "video")
    assert r.status_code == 404 and r.json()["detail"] == "No video masks for this image"
    assert prepare_raw(client, sid, "c2", "A1", "nuclear").json()["detail"] == "No nuclear masks for this image"
    assert prepare_raw(client, sid, "c1", "nope").status_code == 404
    assert prepare_raw(client, sid, "zzz", "A1").status_code == 404
    assert prepare_raw(client, sid, "c1", "A1", "bogus").status_code == 422


def test_prepare_size_mismatch_is_422(tiny_project):
    client, sid, out = tiny_project
    np.save(out / "masks" / "c1" / "A1_masks.npy", np.zeros((10, 10), np.int32))
    r = prepare_raw(client, sid, "c1", "A1")
    assert r.status_code == 422 and r.json()["detail"] == "mask and image sizes differ"


def test_unknown_session_is_404(engine_client):
    assert prepare_raw(engine_client, "nope", "c1", "A1").status_code == 404


def test_other_image_sets_are_warmed(tiny_project):
    client, sid, _ = tiny_project
    get_prepare(client, sid, "c1", "A1")
    assert pyramid.wait_idle()
    session = session_of(sid)
    for f in session.conditions["c1"]["image_sets"]["A2"].values():
        key = pyramid.pyramid_key(Path(f), "plane")
        assert (paths.pyramid_cache_dir() / key / "meta.json").exists()


def test_concurrent_tracked_staging_shares_no_temp_file(tiny_project):
    import threading
    from cellquant.editor.sources import _stage_tracked
    mask = make_mask()
    results, errors = [], []

    def go():
        try:
            results.append(_stage_tracked(mask))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(set(results)) == 1
    assert np.array_equal(np.load(results[0]), mask)
    assert [p.name for p in paths.tracked_cache_dir().iterdir()] == [results[0].name]


def test_fixture_files_are_current():
    script = ROOT / "scripts" / "make_editor_fixtures.py"
    r = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
