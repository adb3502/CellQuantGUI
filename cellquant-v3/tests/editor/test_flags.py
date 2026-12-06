"""editor.flags and ``GET /editor/{sid}/flags``: outlier and qc_rejected flags
for the editor's cell list."""
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from cellquant.api.dependencies import get_session_manager
from cellquant.editor import flags as flags_mod
from cellquant.editor import state
from cellquant.editor.flags import compute_flags, image_is_stale

from tests.editor.conftest import API, get_prepare, make_mask

COND, BASE = "c1", "A1"
# In tiny_project_quantified's c1/A1: cell 1 is an area outlier, cell 2 is
# clean and cell 3 was QC-rejected (max_area 3000).
OUTLIER_ID, CLEAN_ID, REJECTED_ID = 1, 2, 3


def get_flags(client, sid, cond=COND, base=BASE):
    r = client.get(f"{API}/editor/{sid}/flags", params={"condition": cond, "base_name": base})
    assert r.status_code == 200, r.text
    body = r.json()
    # JSON object keys are strings; the cell list reads them as ids.
    body["flags"] = {int(k): v for k, v in body["flags"].items()}
    return body


def session_of(sid):
    return get_session_manager().find_session(sid)


# ── the route, on a project quantified for real ─────────────────────────────


def test_flags_map_outlier_columns(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    r = get_flags(client, sid)
    assert r["quantified"] is True and r["stale"] is False
    assert "outlier:area" in r["flags"][OUTLIER_ID]
    assert "outlier:area" not in r["flags"].get(CLEAN_ID, [])


def test_flags_mark_qc_rejected_cells(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    r = get_flags(client, sid)
    assert r["flags"][REJECTED_ID] == ["qc_rejected"]
    assert "qc_rejected" not in r["flags"].get(OUTLIER_ID, [])


def test_stale_image_gets_no_qc_rejected(tiny_project_quantified):
    """An edit that adds cell 4 is committed: the image is stale, and neither
    the new cell nor the QC-rejected one is called QC-rejected any more."""
    client, sid, out = tiny_project_quantified
    fp = get_prepare(client, sid, COND, BASE)["mask_fingerprint"]
    mask = out / "masks" / COND / f"{BASE}_masks.npy"
    edited = make_mask()
    edited[110:130, 20:60] = 4
    tmp = mask.with_name(f".{mask.name}.cq-4242-0123456789abcdef.tmp")
    with open(tmp, "wb") as f:
        np.save(f, edited)
    c = client.post(f"{API}/editor/{sid}/commit", json={
        "condition": COND, "base_name": BASE, "kind": "cell", "tmp_name": tmp.name,
        "base_fingerprint": fp})
    assert c.status_code == 200, c.text

    r = get_flags(client, sid)
    assert r["stale"] is True and r["quantified"] is True
    assert 4 not in r["flags"]
    assert REJECTED_ID not in r["flags"]
    assert "outlier:area" in r["flags"][OUTLIER_ID]


def test_flags_unquantified_image(tiny_project):
    client, sid, _ = tiny_project
    r = get_flags(client, sid)
    assert {k: r[k] for k in ("quantified", "stale", "flags")} == {"quantified": False, "stale": False, "flags": {}}
    assert r["project_quantified"] is False and r["results_source"] is None
    assert r["results_older_than_mask"] is False


def test_an_image_with_no_rows_in_a_quantified_project_says_so(tiny_project_quantified):
    """c2/A2 has no mask and no rows; the project has results. Nothing records
    whether the image was quantified with no cell passing QC, so the answer
    is "no rows here, but the project has results" and the UI hedges."""
    client, sid, _ = tiny_project_quantified
    r = get_flags(client, sid, "c2", "A2")
    assert r["quantified"] is False and r["flags"] == {}
    assert r["project_quantified"] is True


def test_results_are_read_from_disk_when_the_session_has_none(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    session_of(sid).results_df = None  # e.g. the engine restarted
    r = get_flags(client, sid)
    assert r["quantified"] is True and r["flags"][REJECTED_ID] == ["qc_rejected"]


def test_a_pending_edit_mark_counts_as_stale(tiny_project_quantified):
    """A crash between marking a save and settling it leaves ``pending``: treat it as edited."""
    client, sid, _ = tiny_project_quantified
    session = session_of(sid)
    state.begin_save(session, "cell", COND, BASE, "bob")
    st = state.load_state(session)
    st.stale.clear()  # only the pending edited mark is left
    assert image_is_stale(st, COND, BASE)
    assert not image_is_stale(state.EditorState(), COND, BASE)


def test_unreadable_state_is_a_clear_error_not_a_500(tiny_project_quantified, monkeypatch):
    client, sid, _ = tiny_project_quantified

    def unreadable(_session, *args, **kwargs):
        raise state.StateUnreadable("state.json cannot be read: [WinError 32] in use")

    monkeypatch.setattr(flags_mod.state, "load_state", unreadable)
    r = client.get(f"{API}/editor/{sid}/flags", params={"condition": COND, "base_name": BASE})
    assert r.status_code == 503
    assert "cannot tell whether" in r.json()["detail"]


def _newer_than(path, reference, seconds=2):
    """Give ``path`` an mtime ``seconds`` after ``reference``'s (filesystem clocks are coarse)."""
    ref = reference.stat()
    os.utime(path, ns=(ref.st_atime_ns, ref.st_mtime_ns + seconds * 1_000_000_000))


def _mask(out, cond=COND, base=BASE):
    return out / "masks" / cond / f"{base}_masks.npy"


def test_a_mask_newer_than_the_results_is_stale(tiny_project_quantified):
    """Re-segmented outside the editor (no state.json mark): a cell without a row may be new, so no
    cell is called QC-rejected, and the answer says the results are older than the mask."""
    client, sid, out = tiny_project_quantified
    resegmented = make_mask()
    resegmented[110:130, 20:60] = 4
    np.save(_mask(out), resegmented)
    _newer_than(_mask(out), session_of(sid).get_results_path())
    r = get_flags(client, sid)
    assert r["stale"] is True and r["results_older_than_mask"] is True and r["quantified"] is True
    assert all("qc_rejected" not in f for f in r["flags"].values()), r["flags"]
    assert 4 not in r["flags"] and REJECTED_ID not in r["flags"]
    # Another image, untouched, is not affected.
    other = get_flags(client, sid, "c2", BASE)
    assert other["stale"] is False and other["results_older_than_mask"] is False


def test_results_without_a_timestamp_count_as_older(tiny_project_quantified):
    """Results held only in memory (no results file to date them) cannot vouch for the mask."""
    client, sid, out = tiny_project_quantified
    session_of(sid).get_results_path().unlink()
    r = get_flags(client, sid)
    assert r["quantified"] is True and r["stale"] is True and r["results_older_than_mask"] is True
    assert REJECTED_ID not in r["flags"]


def test_a_pending_mark_makes_the_route_stale(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    state.begin_save(session_of(sid), "cell", COND, BASE, "bob")
    r = get_flags(client, sid)
    assert r["stale"] is True and REJECTED_ID not in r["flags"]


def test_nellie_only_results_are_not_ctcf_results(tiny_project):
    """A project whose only results are Nellie's (mitochondria) has no CTCF rows, outliers or QC."""
    client, sid, _ = tiny_project
    session_of(sid).results_df = pd.DataFrame({
        "Condition": [COND], "ImageSet": [BASE], "CellID": [1], "nellie_branch_length": [3.5]})
    r = get_flags(client, sid)
    assert r["quantified"] is False and r["project_quantified"] is False and r["flags"] == {}
    assert r["results_source"] == "other"


def test_ctcf_results_are_named_as_such(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    assert get_flags(client, sid)["results_source"] == "ctcf"


def test_unknown_session_is_404(tiny_project):
    client, _, _ = tiny_project
    r = client.get(f"{API}/editor/no-such-session/flags", params={"condition": COND, "base_name": BASE})
    assert r.status_code == 404


def test_unknown_image_is_404(tiny_project):
    client, sid, _ = tiny_project
    r = client.get(f"{API}/editor/{sid}/flags", params={"condition": COND, "base_name": "nope"})
    assert r.status_code == 404
    r = client.get(f"{API}/editor/{sid}/flags", params={"condition": "nope", "base_name": BASE})
    assert r.status_code == 404


def test_read_only_session_may_read_flags(tiny_project_read_only):
    client, sid, _ = tiny_project_read_only
    r = get_flags(client, sid)
    assert r["quantified"] is False


# ── quantified and stale come from editor.stale.image_status (Task 10) ─────


def _date_before(path, reference, seconds=5):
    ref = reference.stat()
    os.utime(path, ns=(ref.st_atime_ns, ref.st_mtime_ns - seconds * 1_000_000_000))


def test_a_rewritten_mask_is_stale_even_when_its_date_says_otherwise(tiny_project_quantified):
    """The quantification manifest records the measured mask's fingerprint: a
    mask rewritten since (re-segmented outside the editor) is stale even when
    its file time is older than the results, which the date heuristic alone missed."""
    client, sid, out = tiny_project_quantified
    resegmented = make_mask()
    resegmented[110:130, 20:60] = 4
    np.save(_mask(out), resegmented)
    _date_before(_mask(out), session_of(sid).get_results_path())
    from cellquant.editor import stale as stale_mod
    assert stale_mod.image_status(session_of(sid), COND, BASE)["reason"] == "mask_changed"
    r = get_flags(client, sid)
    assert r["quantified"] is True and r["stale"] is True and r["results_older_than_mask"] is True
    assert 4 not in r["flags"] and REJECTED_ID not in r["flags"]


def test_an_editor_save_makes_the_flags_stale(tiny_project_quantified):
    client, sid, _ = tiny_project_quantified
    state.mark_saved(session_of(sid), "cell", COND, BASE, "bob")
    r = get_flags(client, sid)
    assert r["stale"] is True and r["results_older_than_mask"] is False
    assert REJECTED_ID not in r["flags"]


def test_a_nuclear_mask_saved_in_the_editor_makes_the_cell_flags_stale(tiny_project_quantified):
    """Nucleus / cytoplasm and mitochondrial measurements read the nuclear mask: an editor save of it
    makes the image's results (and so its QC flags) out of date, like a cell-mask save."""
    client, sid, _ = tiny_project_quantified
    assert get_flags(client, sid)["stale"] is False
    state.mark_saved(session_of(sid), "nuclear", COND, BASE, "bob")
    r = get_flags(client, sid)
    assert r["stale"] is True and REJECTED_ID not in r["flags"]


def test_an_image_whose_every_cell_qc_rejected_is_quantified(tiny_project_quantified):
    """The run record says the run measured c1/A1 with no cell passing QC: it
    is quantified (not 'never quantified') and every mask cell is qc_rejected."""
    client, sid, out = tiny_project_quantified
    session = session_of(sid)
    df = session.results_df if session.results_df is not None else session.load_results()
    keep = ~((df["Condition"] == COND) & (df["ImageSet"] == BASE))
    session.results_df = df[keep].reset_index(drop=True)
    session.results_df.to_parquet(session.get_results_path())
    from cellquant.tasks import run_record
    path = run_record.record_path(session.directory)
    data = json.loads(path.read_text(encoding="utf-8"))
    for run in reversed(data["runs"]):
        if run.get("kind") == "quantification":
            run["images"][f"{COND}/{BASE}"]["n_measured"] = 0
            break
    path.write_text(json.dumps(data), encoding="utf-8")
    r = get_flags(client, sid)
    assert r["quantified"] is True and r["stale"] is False
    ids = [int(i) for i in np.unique(np.load(_mask(out))) if i]
    assert r["flags"] == {i: ["qc_rejected"] for i in ids}


# ── the pure functions ──────────────────────────────────────────────────────


@pytest.fixture
def synthetic_results():
    return pd.DataFrame({
        "Condition": [COND, COND, "c2"],
        "ImageSet": [BASE, BASE, BASE],
        "CellID": [1, 2, 3],
        "Area": [1200, 2000, 3200],
        "is_outlier_area": [True, False, True],   # c2's row must not leak into c1
        "is_outlier_ctcf": [False, False, False],
    })


def ids_of_mask():
    return [int(i) for i in np.unique(make_mask()) if i]


def test_compute_flags_on_a_synthetic_table(synthetic_results):
    r = compute_flags(synthetic_results, COND, BASE, ids_of_mask(), stale=False)
    assert r == {"quantified": True, "stale": False,
                 "flags": {1: ["outlier:area"], 3: ["qc_rejected"]}}
    r = compute_flags(synthetic_results, COND, BASE, ids_of_mask() + [4], stale=True)
    assert r["flags"] == {1: ["outlier:area"]}


def test_image_is_stale_checks_cell_and_nuclear_only_for_this_image(tiny_project):
    _, sid, _ = tiny_project
    session = session_of(sid)
    st = state.load_state(session)
    assert not image_is_stale(st, COND, BASE)
    state.mark_saved(session, "nuclear", COND, BASE, "bob")
    st = state.load_state(session)
    assert image_is_stale(st, COND, BASE)
    assert not image_is_stale(st, COND, "A2") and not image_is_stale(st, "c2", BASE)


def test_outlier_flag_for_cell_absent_from_mask_is_dropped():
    df = pd.DataFrame({"Condition": ["c"], "ImageSet": ["i"], "CellID": [9],
                       "is_outlier_area": [True]})
    r = compute_flags(df, "c", "i", [1], stale=False)
    assert r["flags"] == {1: ["qc_rejected"]}


def test_nan_outlier_values_are_not_flags():
    df = pd.DataFrame({"Condition": ["c", "c"], "ImageSet": ["i", "i"], "CellID": [1, 2],
                       "is_outlier_area": [np.nan, True]})
    r = compute_flags(df, "c", "i", [1, 2], stale=False)
    assert r["flags"] == {2: ["outlier:area"]}


def test_no_results_table_at_all():
    assert compute_flags(None, "c", "i", [1], stale=False)["quantified"] is False


def test_mask_ids_are_cached_by_fingerprint(tmp_path, monkeypatch):
    p = tmp_path / "m.npy"
    np.save(p, make_mask())
    loads = []
    real_scan = flags_mod._scan_ids
    monkeypatch.setattr(flags_mod, "_scan_ids", lambda path: loads.append(path) or real_scan(path))
    assert flags_mod.mask_ids(p) == [1, 2, 3]
    assert flags_mod.mask_ids(p) == [1, 2, 3]
    assert len(loads) == 1, "the second read is a cache hit"
    m = make_mask()
    m[0:5, 0:5] = 7
    np.save(p, m)
    # A changed file (size or mtime) is read again.
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert flags_mod.mask_ids(p) == [1, 2, 3, 7]
    assert len(loads) == 2
    assert flags_mod.mask_ids(tmp_path / "missing.npy") == []


def test_the_mask_can_be_replaced_while_its_ids_are_read(tmp_path, monkeypatch):
    """The editor's commit replaces the mask with os.replace, retrying for a second; a scan of a 16k mask
    takes seconds. Between bands the scan holds nothing open, so a replace then goes through (a memory
    map held the file for the whole scan: every commit meanwhile was a 503). A file replaced mid-scan is
    read again whole."""
    p = tmp_path / "m.npy"
    first, second = make_mask(), make_mask()
    second[0:3, 0:3] = 9
    np.save(p, first)
    other = tmp_path / "other.npy"
    np.save(other, second)
    monkeypatch.setattr(flags_mod, "_BAND_PIXELS", first.shape[1])  # one row per band
    real_band = flags_mod._read_band
    replaced = []

    def band(*a, **k):
        out = real_band(*a, **k)
        if not replaced:
            time.sleep(0.02)  # a new mtime
            os.replace(other, p)  # raises PermissionError on Windows while a handle or a map is held
            replaced.append(True)
        return out

    monkeypatch.setattr(flags_mod, "_read_band", band)
    assert flags_mod.mask_ids(p) == [1, 2, 3, 9]
    assert replaced


def test_a_commit_remembers_the_ids_so_flags_do_not_read_the_mask_again(tmp_path, monkeypatch):
    p = tmp_path / "m.npy"
    np.save(p, make_mask())
    flags_mod.remember_ids(p, [0, 3, 1, 2])
    monkeypatch.setattr(flags_mod, "_scan_ids", lambda path: pytest.fail("read the mask"))
    assert flags_mod.mask_ids(p) == [1, 2, 3]
