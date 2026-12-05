"""Background scope through the app: the route passes ``background_scope``
only when given, the run record names the rule used, and a partial update
after an edit equals a full run under "all_objects" (plan 2026-12-04, Task 2)."""
from __future__ import annotations

from pandas.testing import assert_frame_equal

from tests.editor.conftest import API, make_mask
from tests.editor.stale_helpers import add_a2_masks, commit_edit, last_run, run_quant, run_update, session_of


def test_route_passes_the_scope_only_when_given(tiny_project):
    client, sid, out = tiny_project
    run_quant(client, sid)
    rec = last_run(out)
    assert rec["background_scope"] == "kept_cells" and "background_scope" not in rec["params"]
    run_quant(client, sid, background_scope="all_objects")
    rec = last_run(out)
    assert rec["background_scope"] == "all_objects" and rec["params"]["background_scope"] == "all_objects"
    r = client.post(f"{API}/quantification/run", json={"session_id": sid, "background_scope": "everything"})
    assert r.status_code == 422


def test_partial_update_equals_full_run_with_all_objects(tiny_project):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid, background_scope="all_objects")
    edited = make_mask()
    edited[edited == 2] = 0
    commit_edit(client, sid, out, "c1", "A1", edited)
    run_update(client, sid)
    rec = last_run(out)
    assert rec["background_scope"] == "all_objects"
    assert rec.get("reused"), "a partial update reuses the images that were not edited"
    updated = session_of(sid).results_df.copy()
    full = run_quant(client, sid, background_scope="all_objects")
    assert_frame_equal(updated, full, check_exact=True)
